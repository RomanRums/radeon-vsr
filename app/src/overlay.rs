//! Layer B: Smart-WGC (R16G16B16A16_FLOAT on HDR) + DirectComposition HDR Overlay.
//!
//! Enforces every audited Win11 invariant:
//! - Exact Z-Order via `prev = GetWindow(target_hwnd, GW_HWNDPREV)` (NEVER `HWND_TOPMOST`!).
//! - 1.5s clean passthrough when mouse moves over the player window (crisp player controls).
//! - OLED-safe OSD watermark (`Auto Toast` 3.5s, `Subtle` <= 90 nits + 2px/3min pixel shift, `Off`).
//! - Zero-copy D3D11 (WGC) -> D3D12 Shared NT Handle -> 512x512 DirectML FP16 -> OLED ITM HDR.
//! - Instant VRAM release on Game Yield (`suspend_and_trim_vram()` -> drop ORT + Evict() + Trim()).

use crate::orchestrator::OrchestratorEvent;
use radeon_vsr_core::config::{Config, WatermarkMode};
use radeon_vsr_core::policy::EffectiveQuality;
use radeon_vsr_core::protocol::DisplayHdrInfo;
use tokio::sync::mpsc;

pub const MOUSE_PASSTHROUGH_MS: u64 = 1_500;
pub const OSD_TOAST_DURATION_MS: u64 = 3_500;
pub const OSD_PIXEL_SHIFT_PERIOD_MS: u64 = 180_000; // 3 minutes

/// Result of Z-order calculation for positioning the overlay strictly ABOVE `target_hwnd`
/// without ever using `HWND_TOPMOST`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZOrderInsertAfter {
    /// Target is at the top of its non-topmost band -> insert at `HWND_TOP`.
    HwndTop,
    /// Insert immediately after `prev_hwnd` (which sits directly above `target_hwnd`).
    AfterWindow(isize),
}

/// Computes the exact `hWndInsertAfter` parameter for `SetWindowPos` so the overlay sits
/// strictly ABOVE `target_hwnd` and strictly BELOW any window currently above `target_hwnd`.
///
/// NOTE: Passing `target_hwnd` directly to `SetWindowPos` places the overlay *behind* the player!
/// Using `prev = GetWindow(target_hwnd, GW_HWNDPREV)` is mandatory.
pub fn compute_overlay_insert_after(
    prev_hwnd: Option<isize>,
    prev_is_topmost: bool,
    target_is_topmost: bool,
    overlay_hwnd: isize,
) -> ZOrderInsertAfter {
    match prev_hwnd {
        None | Some(0) => ZOrderInsertAfter::HwndTop,
        Some(prev) if prev == overlay_hwnd => ZOrderInsertAfter::AfterWindow(prev),
        Some(_) if prev_is_topmost && !target_is_topmost => ZOrderInsertAfter::HwndTop,
        Some(prev) => ZOrderInsertAfter::AfterWindow(prev),
    }
}

/// Detects whether a window belongs to Telegram Desktop's borderless media viewer
/// (fallback for CPU-decoded FFmpeg videos that don't light up VCN `VideoDecode`).
pub fn is_telegram_media_viewer(
    exe_name: &str,
    has_caption_bar: bool,
    width: i32,
    height: i32,
) -> bool {
    exe_name.eq_ignore_ascii_case("telegram.exe") && !has_caption_bar && width >= 480 && height >= 360
}

/// Tracks 1.5-second mouse-move passthrough so player UI controls remain sharp and unobstructed.
#[derive(Debug, Clone, Default)]
pub struct MousePassthroughState {
    last_pos: Option<(i32, i32)>,
    last_move_ms: Option<u64>,
}

impl MousePassthroughState {
    pub fn update(&mut self, now_ms: u64, cursor: (i32, i32), inside_target: bool) -> bool {
        if !inside_target {
            return self
                .last_move_ms
                .is_some_and(|t| now_ms.saturating_sub(t) < MOUSE_PASSTHROUGH_MS);
        }
        match self.last_pos {
            Some(prev) if prev != cursor => {
                self.last_pos = Some(cursor);
                self.last_move_ms = Some(now_ms);
                true
            }
            None => {
                self.last_pos = Some(cursor);
                false
            }
            Some(_) => self
                .last_move_ms
                .is_some_and(|t| now_ms.saturating_sub(t) < MOUSE_PASSTHROUGH_MS),
        }
    }
}

/// Computes OLED-safe OSD watermark alpha & 2px/3min burn-in pixel-shift coordinates.
#[derive(Debug, Clone, Default)]
pub struct OsdWatermarkState {
    toast_start_ms: Option<u64>,
    last_signature: String,
}

impl OsdWatermarkState {
    pub fn evaluate(
        &mut self,
        now_ms: u64,
        mode: WatermarkMode,
        signature: &str,
    ) -> (f32, (u32, u32)) {
        if signature != self.last_signature {
            self.last_signature = signature.to_string();
            self.toast_start_ms = Some(now_ms);
        }

        let phase = ((now_ms / OSD_PIXEL_SHIFT_PERIOD_MS) % 4) as usize;
        let shift = [(0, 0), (2, 0), (2, 2), (0, 2)][phase];

        match mode {
            WatermarkMode::Off => (0.0, (0, 0)),
            WatermarkMode::Subtle => (0.25, shift),
            WatermarkMode::AutoToast => {
                let Some(start) = self.toast_start_ms else {
                    return (0.0, (0, 0));
                };
                let elapsed = now_ms.saturating_sub(start);
                if elapsed >= OSD_TOAST_DURATION_MS {
                    (0.0, (0, 0))
                } else if elapsed >= OSD_TOAST_DURATION_MS - 400 {
                    let rem = (OSD_TOAST_DURATION_MS - elapsed) as f32 / 400.0;
                    (rem.clamp(0.0, 1.0), (0, 0))
                } else {
                    (1.0, (0, 0))
                }
            }
        }
    }
}

/// Commands sent from the Orchestrator to the Layer B Smart-WGC overlay worker thread.
#[derive(Debug, Clone)]
pub enum OverlayCommand {
    UpdateState {
        config: Config,
        display: DisplayHdrInfo,
        split_screen: bool,
    },
    AttachTarget {
        hwnd: isize,
        exe_name: String,
    },
    Detach,
    SuspendAndTrim,
    Shutdown,
}

/// Telemetry reported back from the Layer B overlay worker to the Orchestrator.
#[derive(Debug, Clone)]
pub struct OverlayStatusReport {
    pub active: bool,
    pub processing: bool,
    pub target_exe: Option<String>,
    pub width: u32,
    pub height: u32,
    pub effective_quality: EffectiveQuality,
    pub hdr_itm_active: bool,
    pub frametime_ms: f32,
    pub model_id: Option<String>,
}

/// Handle held by `main.rs` / `LiveSink` to control the lazy Layer B Smart-WGC overlay thread.
#[derive(Clone)]
pub struct OverlayController {
    tx: mpsc::UnboundedSender<OverlayCommand>,
}

impl OverlayController {
    pub fn send(&self, cmd: OverlayCommand) {
        let _ = self.tx.send(cmd);
    }
}

#[cfg(windows)]
pub fn spawn_overlay_worker(
    initial_config: Config,
    initial_display: DisplayHdrInfo,
    events_tx: mpsc::UnboundedSender<OrchestratorEvent>,
) -> (OverlayController, std::thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let controller = OverlayController { tx };

    let handle = std::thread::Builder::new()
        .name("radeon-vsr-overlay".to_string())
        .spawn(move || {
            win_overlay::run_overlay_loop(initial_config, initial_display, rx, events_tx);
        })
        .expect("failed to spawn Layer B overlay thread");

    (controller, handle)
}

#[cfg(windows)]
mod win_overlay {
    use super::*;
    use radeon_vsr_core::gpu::hdr_itm::{FrameProcessRequest, NativeFrameProcessor};
    use radeon_vsr_core::gpu::is_device_removed_hr;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};
    use tracing::{debug, info, warn};
    use windows::Graphics::Capture::{
        Direct3D11CaptureFramePool, GraphicsCaptureAccess, GraphicsCaptureAccessKind,
        GraphicsCaptureItem, GraphicsCaptureSession,
    };
    use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
    use windows::Graphics::DirectX::DirectXPixelFormat;
    use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
    use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    use windows::Win32::Graphics::DirectComposition::{
        DCompositionCreateDevice, IDCompositionDevice, IDCompositionTarget, IDCompositionVisual,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_ALPHA_MODE_IGNORE, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
    };
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_PRESENT, DXGI_SCALING_STRETCH,
        DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT,
        DXGI_USAGE_UNORDERED_ACCESS, IDXGIDevice, IDXGIFactory2, IDXGISwapChain1, IDXGISwapChain3,
    };
    use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::WinRT::Direct3D11::{
        CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
    };
    use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
    use windows::Win32::System::WinRT::{RO_INIT_MULTITHREADED, RoInitialize, RoUninitialize};
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, GW_HWNDPREV, GWL_EXSTYLE, GetCursorPos,
        GetWindow, GetWindowLongW, GetWindowRect, HWND_TOP, IsIconic, IsWindow, IsWindowVisible,
        RegisterClassExW, SW_HIDE, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOOWNERZORDER,
        SetWindowPos, ShowWindow, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE,
        WS_EX_NOREDIRECTIONBITMAP, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
    };
    use windows::core::{Interface, PCWSTR};

    struct ActiveCapture {
        target_hwnd: HWND,
        target_exe: String,
        overlay_hwnd: HWND,
        swapchain: IDXGISwapChain3,
        swapchain_w: u32,
        swapchain_h: u32,
        is_hdr_pool: bool,
        _dcomp_device: IDCompositionDevice,
        _dcomp_target: IDCompositionTarget,
        _dcomp_visual: IDCompositionVisual,
        frame_pool: Direct3D11CaptureFramePool,
        session: GraphicsCaptureSession,
        last_frame_time_100ns: i64,
        last_frame_instant: Instant,
    }

    impl Drop for ActiveCapture {
        fn drop(&mut self) {
            let _ = self.session.Close();
            let _ = self.frame_pool.Close();
            unsafe {
                let _ = ShowWindow(self.overlay_hwnd, SW_HIDE);
                let _ = DestroyWindow(self.overlay_hwnd);
            }
        }
    }

    fn resolve_manifest_root() -> Option<PathBuf> {
        if let Ok(exe) = std::env::current_exe() {
            for anc in exe.ancestors().take(4) {
                if anc.join("models").join("manifest.json").is_file() {
                    return Some(anc.to_path_buf());
                }
            }
        }
        None
    }

    unsafe extern "system" fn overlay_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    fn create_overlay_hwnd(rect: RECT) -> Result<HWND, String> {
        let hinst = unsafe { GetModuleHandleW(PCWSTR::null()) }.unwrap_or_default();
        let class_name: Vec<u16> = "RadeonVSROverlayClass\0".encode_utf16().collect();
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(overlay_wnd_proc),
            hInstance: hinst.into(),
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..Default::default()
        };
        unsafe { RegisterClassExW(&wc) };

        let w = (rect.right - rect.left).max(16);
        let h = (rect.bottom - rect.top).max(16);
        let ex_style = WS_EX_LAYERED
            | WS_EX_TRANSPARENT
            | WS_EX_NOACTIVATE
            | WS_EX_TOOLWINDOW
            | WS_EX_NOREDIRECTIONBITMAP;

        unsafe {
            CreateWindowExW(
                ex_style,
                PCWSTR(class_name.as_ptr()),
                PCWSTR::null(),
                WS_POPUP,
                rect.left,
                rect.top,
                w,
                h,
                None,
                None,
                Some(hinst.into()),
                None,
            )
        }
        .map_err(|e| format!("CreateWindowExW(overlay): {e}"))
    }

    fn sync_overlay_zorder_and_rect(
        overlay_hwnd: HWND,
        target_hwnd: HWND,
        visible: bool,
    ) -> Option<RECT> {
        if !unsafe { IsWindow(Some(target_hwnd)) }.as_bool()
            || !unsafe { IsWindowVisible(target_hwnd) }.as_bool()
            || unsafe { IsIconic(target_hwnd) }.as_bool()
        {
            unsafe {
                let _ = ShowWindow(overlay_hwnd, SW_HIDE);
            }
            return None;
        }

        let mut rect = RECT::default();
        if unsafe { GetWindowRect(target_hwnd, &mut rect) }.is_err() {
            return None;
        }
        if !visible {
            unsafe {
                let _ = ShowWindow(overlay_hwnd, SW_HIDE);
            }
            return Some(rect);
        }

        // CRITICAL INVARIANT: prev = GetWindow(target_hwnd, GW_HWNDPREV), NEVER HWND_TOPMOST!
        let prev = unsafe { GetWindow(target_hwnd, GW_HWNDPREV) }.ok();
        let target_ex = unsafe { GetWindowLongW(target_hwnd, GWL_EXSTYLE) } as u32;
        let target_topmost = (target_ex & WS_EX_TOPMOST.0) != 0;
        let prev_topmost = prev
            .map(|p| (unsafe { GetWindowLongW(p, GWL_EXSTYLE) } as u32 & WS_EX_TOPMOST.0) != 0)
            .unwrap_or(false);

        let insert_after = match compute_overlay_insert_after(
            prev.map(|p| p.0 as isize),
            prev_topmost,
            target_topmost,
            overlay_hwnd.0 as isize,
        ) {
            ZOrderInsertAfter::HwndTop => HWND_TOP,
            ZOrderInsertAfter::AfterWindow(raw) => HWND(raw as *mut std::ffi::c_void),
        };

        let w = (rect.right - rect.left).max(16);
        let h = (rect.bottom - rect.top).max(16);
        unsafe {
            let _ = SetWindowPos(
                overlay_hwnd,
                Some(insert_after),
                rect.left,
                rect.top,
                w,
                h,
                SWP_NOACTIVATE | SWP_NOOWNERZORDER,
            );
            let _ = ShowWindow(overlay_hwnd, SW_SHOWNOACTIVATE);
        }
        Some(rect)
    }

    fn create_active_capture(
        proc: &NativeFrameProcessor,
        target_hwnd: HWND,
        target_exe: String,
        display: &DisplayHdrInfo,
    ) -> Result<ActiveCapture, String> {
        let mut rect = RECT::default();
        unsafe { GetWindowRect(target_hwnd, &mut rect) }
            .map_err(|e| format!("GetWindowRect: {e}"))?;
        let w = ((rect.right - rect.left).max(360)) as u32;
        let h = ((rect.bottom - rect.top).max(240)) as u32;

        // 1. Create WinRT GraphicsCaptureItem for target HWND
        let interop: IGraphicsCaptureItemInterop =
            windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
                .map_err(|e| format!("IGraphicsCaptureItemInterop factory: {e}"))?;
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(target_hwnd) }
            .map_err(|e| format!("WGC CreateForWindow: {e}"))?;

        let dxgi_dev: IDXGIDevice = proc
            .devices
            .d3d11_device
            .cast()
            .map_err(|e| format!("cast IDXGIDevice: {e}"))?;
        let winrt_insp = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi_dev) }
            .map_err(|e| format!("CreateDirect3D11DeviceFromDXGIDevice: {e}"))?;
        let winrt_d3d: IDirect3DDevice = winrt_insp
            .cast()
            .map_err(|e| format!("cast IDirect3DDevice: {e}"))?;

        // CRITICAL HDR INVARIANT: On HDR displays ALWAYS allocate WGC pool in R16G16B16A16Float!
        let is_hdr_pool = display.hdr_active;
        let wgc_fmt = if is_hdr_pool {
            DirectXPixelFormat::R16G16B16A16Float
        } else {
            DirectXPixelFormat::B8G8R8A8UIntNormalized
        };
        let item_size = item.Size().map_err(|e| format!("item.Size: {e}"))?;
        let frame_pool =
            Direct3D11CaptureFramePool::CreateFreeThreaded(&winrt_d3d, wgc_fmt, 2, item_size)
                .map_err(|e| format!("CreateFreeThreaded: {e}"))?;
        let session = frame_pool
            .CreateCaptureSession(&item)
            .map_err(|e| format!("CreateCaptureSession: {e}"))?;
        // Phase 3 Win11 24H2+ Borderless WGC invariant: request Borderless access BEFORE SetIsBorderRequired(false)
        // Succeeds automatically once Sparse MSIX is registered; gracefully ignored when running unpackaged.
        if let Ok(op) = GraphicsCaptureAccess::RequestAccessAsync(GraphicsCaptureAccessKind::Borderless) {
            let _ = op.get();
        }
        let _ = session.SetIsBorderRequired(false);
        let _ = session.SetIsCursorCaptureEnabled(false);

        // 2. Create DirectComposition HDR SwapChain bound to overlay HWND
        let overlay_hwnd = create_overlay_hwnd(rect)?;
        let factory: IDXGIFactory2 =
            unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
                .map_err(|e| format!("CreateDXGIFactory2: {e}"))?;
        let sc_fmt = if is_hdr_pool {
            DXGI_FORMAT_R16G16B16A16_FLOAT
        } else {
            DXGI_FORMAT_B8G8R8A8_UNORM
        };
        let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: w,
            Height: h,
            Format: sc_fmt,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT | DXGI_USAGE_UNORDERED_ACCESS,
            BufferCount: 2,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: 0,
        };
        let sc1: IDXGISwapChain1 = unsafe {
            factory.CreateSwapChainForComposition(&proc.devices.d3d12_queue, &sc_desc, None)
        }
        .map_err(|e| format!("CreateSwapChainForComposition: {e}"))?;
        let swapchain: IDXGISwapChain3 = sc1
            .cast()
            .map_err(|e| format!("cast IDXGISwapChain3: {e}"))?;
        if is_hdr_pool {
            let _ = unsafe {
                swapchain.SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709)
            };
        }

        let dcomp_device: IDCompositionDevice = unsafe { DCompositionCreateDevice(None) }
            .map_err(|e| format!("DCompositionCreateDevice: {e}"))?;
        let dcomp_target = unsafe { dcomp_device.CreateTargetForHwnd(overlay_hwnd, true) }
            .map_err(|e| format!("CreateTargetForHwnd: {e}"))?;
        let dcomp_visual = unsafe { dcomp_device.CreateVisual() }
            .map_err(|e| format!("CreateVisual: {e}"))?;
        unsafe {
            dcomp_visual
                .SetContent(&swapchain)
                .map_err(|e| format!("SetContent: {e}"))?;
            dcomp_target
                .SetRoot(&dcomp_visual)
                .map_err(|e| format!("SetRoot: {e}"))?;
            dcomp_device.Commit().map_err(|e| format!("Commit: {e}"))?;
        }

        session
            .StartCapture()
            .map_err(|e| format!("StartCapture: {e}"))?;

        info!(
            target = target_exe,
            width = w,
            height = h,
            hdr_pool = is_hdr_pool,
            "Smart-WGC + DirectComposition HDR overlay attached"
        );

        Ok(ActiveCapture {
            target_hwnd,
            target_exe,
            overlay_hwnd,
            swapchain,
            swapchain_w: w,
            swapchain_h: h,
            is_hdr_pool,
            _dcomp_device: dcomp_device,
            _dcomp_target: dcomp_target,
            _dcomp_visual: dcomp_visual,
            frame_pool,
            session,
            last_frame_time_100ns: -1,
            last_frame_instant: Instant::now(),
        })
    }

    pub fn run_overlay_loop(
        mut config: Config,
        mut display: DisplayHdrInfo,
        mut rx: mpsc::UnboundedReceiver<OverlayCommand>,
        events_tx: mpsc::UnboundedSender<OrchestratorEvent>,
    ) {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let _ = RoInitialize(RO_INIT_MULTITHREADED);
        }

        // Lazy-initialized ONLY when Layer B actually attaches (keeps idle RAM < 20 MB and 0% GPU!)
        let mut processor: Option<NativeFrameProcessor> = None;
        let mut capture: Option<ActiveCapture> = None;
        let mut split_screen = false;
        let mut mouse_state = MousePassthroughState::default();
        let mut osd_state = OsdWatermarkState::default();
        let start = Instant::now();
        let mut last_report = Instant::now() - Duration::from_secs(1);

        loop {
            while let Ok(cmd) = rx.try_recv() {
                match cmd {
                    OverlayCommand::UpdateState {
                        config: c,
                        display: d,
                        split_screen: sp,
                    } => {
                        let hdr_changed = d.hdr_active != display.hdr_active;
                        config = c;
                        display = d;
                        split_screen = sp;
                        if !config.enabled {
                            capture = None;
                            let _ = events_tx.send(OrchestratorEvent::OverlayStatus(
                                OverlayStatusReport {
                                    active: false,
                                    processing: false,
                                    target_exe: None,
                                    width: 0,
                                    height: 0,
                                    effective_quality: EffectiveQuality::Bypass,
                                    hdr_itm_active: false,
                                    frametime_ms: 0.0,
                                    model_id: None,
                                },
                            ));
                        } else if hdr_changed && let Some(cap) = capture.take() {
                            let target_hwnd = cap.target_hwnd;
                            let target_exe = cap.target_exe.clone();
                            drop(cap);
                            // Recreate WGC pool + swapchain on Win+Alt+B HDR<->SDR toggle
                            if let Some(proc) = processor.as_ref() {
                                capture = create_active_capture(
                                    proc,
                                    target_hwnd,
                                    target_exe,
                                    &display,
                                )
                                .ok();
                            }
                        }
                    }
                    OverlayCommand::AttachTarget { hwnd, exe_name } => {
                        if !config.enabled || config.is_wgc_excluded(&exe_name) {
                            continue;
                        }
                        if capture
                            .as_ref()
                            .is_some_and(|c| c.target_hwnd.0 as isize == hwnd)
                        {
                            continue;
                        }
                        if processor.is_none() {
                            match NativeFrameProcessor::new(resolve_manifest_root()) {
                                Ok(p) => processor = Some(p),
                                Err(err) => {
                                    warn!(error = %err, "Failed to initialize Layer B NativeFrameProcessor");
                                    continue;
                                }
                            }
                        }
                        capture = None;
                        if let Some(proc) = processor.as_ref() {
                            match create_active_capture(
                                proc,
                                HWND(hwnd as *mut std::ffi::c_void),
                                exe_name,
                                &display,
                            ) {
                                Ok(c) => capture = Some(c),
                                Err(err) => debug!(error = %err, "Smart-WGC attach skipped"),
                            }
                        }
                    }
                    OverlayCommand::Detach => {
                        if capture.take().is_some() {
                            let _ = events_tx.send(OrchestratorEvent::OverlayStatus(
                                OverlayStatusReport {
                                    active: false,
                                    processing: false,
                                    target_exe: None,
                                    width: 0,
                                    height: 0,
                                    effective_quality: EffectiveQuality::Bypass,
                                    hdr_itm_active: false,
                                    frametime_ms: 0.0,
                                    model_id: None,
                                },
                            ));
                        }
                    }
                    OverlayCommand::SuspendAndTrim => {
                        capture = None;
                        if let Some(proc) = processor.as_mut() {
                            proc.suspend_and_trim_vram();
                        }
                        let _ = events_tx.send(OrchestratorEvent::OverlayStatus(
                            OverlayStatusReport {
                                active: false,
                                processing: false,
                                target_exe: None,
                                width: 0,
                                height: 0,
                                effective_quality: EffectiveQuality::Bypass,
                                hdr_itm_active: false,
                                frametime_ms: 0.0,
                                model_id: None,
                            },
                        ));
                    }
                    OverlayCommand::Shutdown => {
                        drop(capture.take());
                        if let Some(proc) = processor.as_mut() {
                            proc.suspend_and_trim_vram();
                        }
                        unsafe {
                            RoUninitialize();
                            CoUninitialize();
                        }
                        return;
                    }
                }
            }

            if let (Some(cap), Some(proc)) = (capture.as_mut(), processor.as_mut()) {
                let now_ms = start.elapsed().as_millis() as u64;

                // Check mouse-move 1.5s passthrough
                let mut pt = POINT::default();
                let _ = unsafe { GetCursorPos(&mut pt) };
                let mut rect = RECT::default();
                let rect_ok = unsafe { GetWindowRect(cap.target_hwnd, &mut rect) }.is_ok();
                let inside = rect_ok
                    && pt.x >= rect.left
                    && pt.x <= rect.right
                    && pt.y >= rect.top
                    && pt.y <= rect.bottom;
                let mouse_passthrough = mouse_state.update(now_ms, (pt.x, pt.y), inside);

                let Some(valid_rect) =
                    sync_overlay_zorder_and_rect(cap.overlay_hwnd, cap.target_hwnd, !mouse_passthrough)
                else {
                    // Target closed or minimized -> detach cleanly
                    capture = None;
                    let _ = events_tx.send(OrchestratorEvent::OverlayStatus(OverlayStatusReport {
                        active: false,
                        processing: false,
                        target_exe: None,
                        width: 0,
                        height: 0,
                        effective_quality: EffectiveQuality::Bypass,
                        hdr_itm_active: false,
                        frametime_ms: 0.0,
                        model_id: None,
                    }));
                    continue;
                };

                if mouse_passthrough {
                    std::thread::sleep(Duration::from_millis(16));
                    continue;
                }

                // Poll next WGC frame (non-blocking, deduplicates identical timestamps!)
                if let Ok(frame) = cap.frame_pool.TryGetNextFrame() {
                    let ts = frame.SystemRelativeTime().map(|t| t.Duration).unwrap_or(0);
                    if ts != cap.last_frame_time_100ns {
                        cap.last_frame_time_100ns = ts;
                        cap.last_frame_instant = Instant::now();

                        if let Ok(surface) = frame.Surface()
                            && let Ok(access) = surface.cast::<IDirect3DDxgiInterfaceAccess>()
                            && let Ok(wgc_tex) =
                                (unsafe { access.GetInterface::<ID3D11Texture2D>() })
                        {
                            let mut desc = Default::default();
                            unsafe { wgc_tex.GetDesc(&mut desc) };

                            let dst_w = ((valid_rect.right - valid_rect.left).max(16)) as u32;
                            let dst_h = ((valid_rect.bottom - valid_rect.top).max(16)) as u32;
                            if dst_w != cap.swapchain_w || dst_h != cap.swapchain_h {
                                let _ = proc.devices.flush_d3d12();
                                let sc_fmt = if cap.is_hdr_pool {
                                    DXGI_FORMAT_R16G16B16A16_FLOAT
                                } else {
                                    DXGI_FORMAT_B8G8R8A8_UNORM
                                };
                                if unsafe {
                                    cap.swapchain.ResizeBuffers(2, dst_w, dst_h, sc_fmt, Default::default())
                                }
                                .is_ok()
                                {
                                    cap.swapchain_w = dst_w;
                                    cap.swapchain_h = dst_h;
                                }
                            }

                            let idx = unsafe { cap.swapchain.GetCurrentBackBufferIndex() };
                            if let Ok(backbuf) =
                                unsafe { cap.swapchain.GetBuffer::<ID3D12Resource>(idx) }
                            {
                                let sc_fmt = if cap.is_hdr_pool {
                                    DXGI_FORMAT_R16G16B16A16_FLOAT
                                } else {
                                    DXGI_FORMAT_B8G8R8A8_UNORM
                                };
                                let sig = format!(
                                    "{}:{:?}:{}",
                                    cap.target_exe, config.quality, config.video_hdr && display.hdr_active
                                );
                                let (alpha, shift) =
                                    osd_state.evaluate(now_ms, config.watermark, &sig);

                                let req = FrameProcessRequest {
                                    src_width: desc.Width,
                                    src_height: desc.Height,
                                    dst_width: cap.swapchain_w,
                                    dst_height: cap.swapchain_h,
                                    is_scrgb: cap.is_hdr_pool,
                                    quality_mode: config.quality,
                                    video_hdr: config.video_hdr,
                                    display: display.clone(),
                                    split_screen,
                                    watermark: config.watermark,
                                    watermark_alpha: alpha,
                                    pixel_shift: shift,
                                    now_ms,
                                };

                                match proc.process_wgc_frame(&wgc_tex, desc.Format, &backbuf, sc_fmt, &req) {
                                    Ok(res) => {
                                        let present_hr = unsafe {
                                            cap.swapchain.Present(0, DXGI_PRESENT(0))
                                        };
                                        if is_device_removed_hr(present_hr) {
                                            warn!("DXGI_ERROR_DEVICE_REMOVED (TDR) in Layer B; recovering cleanly");
                                            capture = None;
                                            processor = None;
                                            continue;
                                        }
                                        if last_report.elapsed() >= Duration::from_millis(500) {
                                            last_report = Instant::now();
                                            let _ = events_tx.send(OrchestratorEvent::OverlayStatus(
                                                OverlayStatusReport {
                                                    active: true,
                                                    processing: true,
                                                    target_exe: Some(cap.target_exe.clone()),
                                                    width: desc.Width,
                                                    height: desc.Height,
                                                    effective_quality: res.effective_quality,
                                                    hdr_itm_active: res.hdr_itm_active,
                                                    frametime_ms: res.frametime_ms,
                                                    model_id: res.model_id,
                                                },
                                            ));
                                        }
                                    }
                                    Err(radeon_vsr_core::gpu::GpuError::DeviceRemoved(msg)) => {
                                        warn!(msg, "D3D12 TDR detected; resetting Layer B");
                                        capture = None;
                                        processor = None;
                                        continue;
                                    }
                                    Err(err) => {
                                        debug!(error = %err, "Layer B frame processing error");
                                    }
                                }
                            }
                        }
                    }
                    let _ = frame.Close();
                } else if cap.last_frame_instant.elapsed() > Duration::from_secs(5) {
                    // Sticky detach after 5s with zero new video frames (playback stopped)
                    capture = None;
                    let _ = events_tx.send(OrchestratorEvent::OverlayStatus(OverlayStatusReport {
                        active: false,
                        processing: false,
                        target_exe: None,
                        width: 0,
                        height: 0,
                        effective_quality: EffectiveQuality::Bypass,
                        hdr_itm_active: false,
                        frametime_ms: 0.0,
                        model_id: None,
                    }));
                }

                std::thread::sleep(Duration::from_millis(4));
            } else {
                // Idle: 0% GPU, sleep efficiently awaiting commands
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zorder_places_overlay_strictly_above_target_without_topmost() {
        // Target is top window (no GW_HWNDPREV) -> HWND_TOP
        assert_eq!(
            compute_overlay_insert_after(None, false, false, 999),
            ZOrderInsertAfter::HwndTop
        );
        // Window above target is normal non-topmost -> insert after prev (strictly above target!)
        assert_eq!(
            compute_overlay_insert_after(Some(42), false, false, 999),
            ZOrderInsertAfter::AfterWindow(42)
        );
        // Window above target is TOPMOST while target is normal -> HWND_TOP (top of normal band!)
        assert_eq!(
            compute_overlay_insert_after(Some(77), true, false, 999),
            ZOrderInsertAfter::HwndTop
        );
    }

    #[test]
    fn mouse_passthrough_holds_for_1_5_seconds_after_cursor_motion() {
        let mut mp = MousePassthroughState::default();
        assert!(!mp.update(0, (500, 500), true));
        // Cursor moves -> immediate passthrough
        assert!(mp.update(100, (520, 500), true));
        assert!(mp.update(1_599, (520, 500), true));
        // After 1.5s stationary -> exits passthrough
        assert!(!mp.update(1_600, (520, 500), true));
    }

    #[test]
    fn osd_watermark_auto_toast_and_subtle_pixel_shift() {
        let mut osd = OsdWatermarkState::default();
        let (a0, _) = osd.evaluate(0, WatermarkMode::AutoToast, "tg:q3:true");
        assert!((a0 - 1.0).abs() < 1e-4);
        let (a_end, _) = osd.evaluate(OSD_TOAST_DURATION_MS, WatermarkMode::AutoToast, "tg:q3:true");
        assert_eq!(a_end, 0.0);

        let (a_sub0, s0) = osd.evaluate(0, WatermarkMode::Subtle, "tg:q3:true");
        let (a_sub1, s1) = osd.evaluate(OSD_PIXEL_SHIFT_PERIOD_MS, WatermarkMode::Subtle, "tg:q3:true");
        assert!((a_sub0 - 0.25).abs() < 1e-4);
        assert!((a_sub1 - 0.25).abs() < 1e-4);
        assert_ne!(s0, s1, "pixel-shift must move by 2px every 3 minutes");
    }

    #[test]
    fn detects_telegram_borderless_media_viewer() {
        assert!(is_telegram_media_viewer("Telegram.exe", false, 1920, 1080));
        assert!(!is_telegram_media_viewer("Telegram.exe", true, 1200, 900));
        assert!(!is_telegram_media_viewer("vlc.exe", false, 1920, 1080));
    }
}
