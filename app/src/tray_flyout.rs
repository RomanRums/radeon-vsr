//! System Tray (3 procedural RGBA colors) + Adrenalin-style Direct2D/DirectWrite Acrylic Flyout.
//!
//! Strict Phase 3 invariants:
//! - Exactly 4 controls: Master Toggle, Quality (Auto/1/2/3/4), Video HDR, Watermark (Toast/Subtle/Off)
//!   plus live status line, Split-Screen shortcut, and Exit.
//! - Direct2D + DirectWrite + `DWMSBT_TRANSIENTWINDOW` Acrylic (`WS_POPUP`).
//! - ALL Direct2D / DirectWrite GPU resources are created lazily ONLY when the flyout opens and
//!   destroyed immediately when closed -> 0% GPU and < 20 MB RAM in idle!
//! - Left-click on tray icon opens the Acrylic Adrenalin Flyout; right-click opens the quick dark Win32 menu.

use crate::orchestrator::{OrchestratorEvent, TraySnapshot, UserAction};
use radeon_vsr_core::config::{QualityMode, WatermarkMode, parse_hotkey};
use radeon_vsr_core::policy::TrayStatus;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tracing::{info, warn};

// ---------------------------------------------------------------------------
// Flyout Logical Geometry (DIPs at 96 DPI) & Pure Unit-Tested Hit-Testing
// ---------------------------------------------------------------------------
pub const FLYOUT_WIDTH_DIP: f32 = 328.0;
pub const FLYOUT_HEIGHT_DIP: f32 = 342.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DipRect {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl DipRect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        }
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        x >= self.left && x <= self.right && y >= self.top && y <= self.bottom
    }
}

pub const RECT_MASTER_ROW: DipRect = DipRect::new(16.0, 68.0, 296.0, 36.0);
pub const RECT_QUALITY_SEGMENTS: [DipRect; 5] = [
    DipRect::new(16.0, 130.0, 68.0, 28.0),  // Auto
    DipRect::new(88.0, 130.0, 52.0, 28.0),  // 1
    DipRect::new(144.0, 130.0, 52.0, 28.0), // 2
    DipRect::new(200.0, 130.0, 52.0, 28.0), // 3
    DipRect::new(256.0, 130.0, 56.0, 28.0), // 4
];
pub const RECT_HDR_ROW: DipRect = DipRect::new(16.0, 168.0, 296.0, 36.0);
pub const RECT_WATERMARK_SEGMENTS: [DipRect; 3] = [
    DipRect::new(16.0, 228.0, 96.0, 28.0),  // Auto Toast
    DipRect::new(116.0, 228.0, 96.0, 28.0), // Subtle
    DipRect::new(216.0, 228.0, 96.0, 28.0), // Off
];
pub const RECT_SPLIT_BTN: DipRect = DipRect::new(16.0, 268.0, 296.0, 26.0);
pub const RECT_STARTUP_BTN: DipRect = DipRect::new(16.0, 302.0, 132.0, 26.0);
pub const RECT_RESTART_BTN: DipRect = DipRect::new(154.0, 302.0, 82.0, 26.0);
pub const RECT_EXIT_BTN: DipRect = DipRect::new(242.0, 302.0, 70.0, 26.0);

/// Pure DIP hit-test mapping a pointer click inside the Adrenalin flyout to a `UserAction`.
pub fn hit_test_flyout(x_dip: f32, y_dip: f32) -> Option<UserAction> {
    if RECT_MASTER_ROW.contains(x_dip, y_dip) {
        return Some(UserAction::ToggleEnabled);
    }
    let quality_modes = [
        QualityMode::Auto,
        QualityMode::Q1,
        QualityMode::Q2,
        QualityMode::Q3,
        QualityMode::Q4,
    ];
    for (rect, mode) in RECT_QUALITY_SEGMENTS.iter().zip(quality_modes) {
        if rect.contains(x_dip, y_dip) {
            return Some(UserAction::SetQuality(mode));
        }
    }
    if RECT_HDR_ROW.contains(x_dip, y_dip) {
        return Some(UserAction::ToggleVideoHdr);
    }
    let wm_modes = [
        WatermarkMode::AutoToast,
        WatermarkMode::Subtle,
        WatermarkMode::Off,
    ];
    for (rect, mode) in RECT_WATERMARK_SEGMENTS.iter().zip(wm_modes) {
        if rect.contains(x_dip, y_dip) {
            return Some(UserAction::SetWatermark(mode));
        }
    }
    if RECT_SPLIT_BTN.contains(x_dip, y_dip) {
        return Some(UserAction::ToggleSplitScreen);
    }
    if RECT_STARTUP_BTN.contains(x_dip, y_dip) {
        return Some(UserAction::ToggleLaunchAtStartup);
    }
    if RECT_RESTART_BTN.contains(x_dip, y_dip) {
        return Some(UserAction::Restart);
    }
    if RECT_EXIT_BTN.contains(x_dip, y_dip) {
        return Some(UserAction::Quit);
    }
    None
}

/// Computes PerMonitorV2 DPI-scaled popup position clamped strictly inside the monitor work area.
pub fn compute_flyout_position(
    cursor: (i32, i32),
    size: (i32, i32),
    work_area: (i32, i32, i32, i32),
) -> (i32, i32) {
    let (cursor_x, cursor_y) = cursor;
    let (win_w, win_h) = size;
    let (work_left, work_top, work_right, work_bottom) = work_area;
    let margin = 10;
    let x = (cursor_x - win_w / 2).clamp(work_left + margin, (work_right - win_w - margin).max(work_left));
    let y = if cursor_y - win_h - margin >= work_top {
        cursor_y - win_h - margin
    } else {
        (work_bottom - win_h - margin).max(work_top + margin)
    };
    (x, y)
}

#[cfg(windows)]
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};

#[cfg(windows)]
const WM_TRAY_CALLBACK: u32 = windows::Win32::UI::WindowsAndMessaging::WM_APP + 1;
#[cfg(windows)]
const WM_UPDATE_TRAY_STATE: u32 = windows::Win32::UI::WindowsAndMessaging::WM_APP + 2;
#[cfg(windows)]
const WM_REQUEST_QUIT: u32 = windows::Win32::UI::WindowsAndMessaging::WM_APP + 3;

#[cfg(windows)]
const HOTKEY_SPLIT_SCREEN_ID: i32 = 1;
#[cfg(windows)]
const TRAY_ICON_UID: u32 = 1001;

#[cfg(windows)]
const CMD_TOGGLE_ENABLED: usize = 1001;
#[cfg(windows)]
const CMD_QUALITY_AUTO: usize = 1010;
#[cfg(windows)]
const CMD_QUALITY_1: usize = 1011;
#[cfg(windows)]
const CMD_QUALITY_2: usize = 1012;
#[cfg(windows)]
const CMD_QUALITY_3: usize = 1013;
#[cfg(windows)]
const CMD_QUALITY_4: usize = 1014;
#[cfg(windows)]
const CMD_TOGGLE_HDR: usize = 1020;
#[cfg(windows)]
const CMD_WM_AUTO_TOAST: usize = 1030;
#[cfg(windows)]
const CMD_WM_SUBTLE: usize = 1031;
#[cfg(windows)]
const CMD_WM_OFF: usize = 1032;
#[cfg(windows)]
const CMD_TOGGLE_SPLIT_SCREEN: usize = 1040;
#[cfg(windows)]
const CMD_TOGGLE_STARTUP: usize = 1041;
#[cfg(windows)]
const CMD_RESTART: usize = 1098;
#[cfg(windows)]
const CMD_EXIT: usize = 1099;

/// Handle used by the Orchestrator to push live status updates to the Win32 Tray thread.
#[derive(Clone)]
pub struct TrayController {
    shared: Arc<Mutex<TraySnapshot>>,
    #[cfg(windows)]
    hwnd: Arc<Mutex<Option<isize>>>,
}

impl TrayController {
    pub fn update(&self, snapshot: TraySnapshot) {
        if let Ok(mut guard) = self.shared.lock() {
            *guard = snapshot;
        }
        #[cfg(windows)]
        if let Ok(hwnd_guard) = self.hwnd.lock()
            && let Some(raw) = *hwnd_guard
        {
            unsafe {
                let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                    Some(HWND(raw as *mut std::ffi::c_void)),
                    WM_UPDATE_TRAY_STATE,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }

    pub fn shutdown(&self) {
        #[cfg(windows)]
        if let Ok(hwnd_guard) = self.hwnd.lock()
            && let Some(raw) = *hwnd_guard
        {
            unsafe {
                let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                    Some(HWND(raw as *mut std::ffi::c_void)),
                    WM_REQUEST_QUIT,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }
}

#[cfg(windows)]
struct TrayWindowState {
    shared: Arc<Mutex<TraySnapshot>>,
    events_tx: mpsc::UnboundedSender<OrchestratorEvent>,
    display_refresh_tx: mpsc::UnboundedSender<()>,
    icon_red: windows::Win32::UI::WindowsAndMessaging::HICON,
    icon_amber: windows::Win32::UI::WindowsAndMessaging::HICON,
    icon_gray: windows::Win32::UI::WindowsAndMessaging::HICON,
    hotkey_registered: bool,
    flyout_hwnd: Option<HWND>,
}

/// Lazily-created Direct2D + DirectWrite resources — exist ONLY while the Acrylic flyout is open!
#[cfg(windows)]
struct FlyoutRenderState {
    shared: Arc<Mutex<TraySnapshot>>,
    events_tx: mpsc::UnboundedSender<OrchestratorEvent>,
    tray_hwnd: HWND,
    d2d_factory: windows::Win32::Graphics::Direct2D::ID2D1Factory,
    target: Option<windows::Win32::Graphics::Direct2D::ID2D1HwndRenderTarget>,
    fmt_title: windows::Win32::Graphics::DirectWrite::IDWriteTextFormat,
    fmt_sub: windows::Win32::Graphics::DirectWrite::IDWriteTextFormat,
    fmt_label: windows::Win32::Graphics::DirectWrite::IDWriteTextFormat,
    fmt_pill: windows::Win32::Graphics::DirectWrite::IDWriteTextFormat,
    hover: Option<UserAction>,
}

#[cfg(windows)]
fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn rgba(r: u8, g: u8, b: u8, a: f32) -> windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F {
    windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a,
    }
}

#[cfg(windows)]
fn to_d2d_rect(r: DipRect) -> windows::Win32::Graphics::Direct2D::Common::D2D_RECT_F {
    windows::Win32::Graphics::Direct2D::Common::D2D_RECT_F {
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
    }
}

#[cfg(windows)]
impl FlyoutRenderState {
    fn create(
        shared: Arc<Mutex<TraySnapshot>>,
        events_tx: mpsc::UnboundedSender<OrchestratorEvent>,
        tray_hwnd: HWND,
    ) -> Result<Self, String> {
        use windows::Win32::Graphics::Direct2D::{
            D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1CreateFactory, ID2D1Factory,
        };
        use windows::Win32::Graphics::DirectWrite::{
            DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD,
            DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER,
            DWRITE_TEXT_ALIGNMENT_LEADING, DWriteCreateFactory, IDWriteFactory,
        };
        use windows::core::PCWSTR;

        let d2d_factory: ID2D1Factory =
            unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }
                .map_err(|e| format!("D2D1CreateFactory: {e}"))?;
        let dwrite_factory: IDWriteFactory =
            unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }
                .map_err(|e| format!("DWriteCreateFactory: {e}"))?;

        let font = to_wide_null("Segoe UI Variable Text");
        let locale = to_wide_null("en-us");

        let make_fmt = |size: f32, weight, center: bool| {
            let fmt = unsafe {
                dwrite_factory.CreateTextFormat(
                    PCWSTR(font.as_ptr()),
                    None,
                    weight,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size,
                    PCWSTR(locale.as_ptr()),
                )
            }
            .map_err(|e| format!("CreateTextFormat: {e}"))?;
            unsafe {
                let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
                let _ = fmt.SetTextAlignment(if center {
                    DWRITE_TEXT_ALIGNMENT_CENTER
                } else {
                    DWRITE_TEXT_ALIGNMENT_LEADING
                });
            }
            Ok::<_, String>(fmt)
        };

        Ok(Self {
            shared,
            events_tx,
            tray_hwnd,
            fmt_title: make_fmt(13.5, DWRITE_FONT_WEIGHT_SEMI_BOLD, false)?,
            fmt_sub: make_fmt(11.0, DWRITE_FONT_WEIGHT_NORMAL, false)?,
            fmt_label: make_fmt(12.5, DWRITE_FONT_WEIGHT_MEDIUM, false)?,
            fmt_pill: make_fmt(11.5, DWRITE_FONT_WEIGHT_SEMI_BOLD, true)?,
            d2d_factory,
            target: None,
            hover: None,
        })
    }

    fn ensure_target(&mut self, hwnd: HWND) -> Result<(), String> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct2D::Common::{
            D2D_SIZE_U, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_PIXEL_FORMAT,
        };
        use windows::Win32::Graphics::Direct2D::{
            D2D1_HWND_RENDER_TARGET_PROPERTIES, D2D1_PRESENT_OPTIONS_NONE,
            D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_DEFAULT,
            D2D1_RENDER_TARGET_USAGE_NONE,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
        use windows::Win32::UI::HiDpi::GetDpiForWindow;
        use windows::Win32::UI::WindowsAndMessaging::GetClientRect;

        if self.target.is_some() {
            return Ok(());
        }
        let mut rc = RECT::default();
        unsafe { GetClientRect(hwnd, &mut rc) }.map_err(|e| format!("GetClientRect: {e}"))?;
        let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96) as f32;

        let props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_DEFAULT,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: dpi,
            dpiY: dpi,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: Default::default(),
        };
        let hwnd_props = D2D1_HWND_RENDER_TARGET_PROPERTIES {
            hwnd,
            pixelSize: D2D_SIZE_U {
                width: (rc.right - rc.left).max(1) as u32,
                height: (rc.bottom - rc.top).max(1) as u32,
            },
            presentOptions: D2D1_PRESENT_OPTIONS_NONE,
        };
        let rt = unsafe { self.d2d_factory.CreateHwndRenderTarget(&props, &hwnd_props) }
            .map_err(|e| format!("CreateHwndRenderTarget: {e}"))?;
        self.target = Some(rt);
        Ok(())
    }

    fn paint(&mut self, hwnd: HWND) {
        use windows::Win32::Graphics::Direct2D::Common::D2D_POINT_2F;
        use windows::Win32::Graphics::Direct2D::{
            D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_ELLIPSE, D2D1_ROUNDED_RECT,
        };

        if self.ensure_target(hwnd).is_err() {
            return;
        }
        let Some(rt) = &self.target else {
            return;
        };
        let Ok(snap) = self.shared.lock().map(|s| s.clone()) else {
            return;
        };

        let Ok(br_surface) = (unsafe { rt.CreateSolidColorBrush(&rgba(16, 17, 20, 0.72), None) }) else {
            return;
        };
        let Ok(br_card) = (unsafe { rt.CreateSolidColorBrush(&rgba(255, 255, 255, 0.06), None) }) else {
            return;
        };
        let Ok(br_card_hover) = (unsafe { rt.CreateSolidColorBrush(&rgba(255, 255, 255, 0.11), None) }) else {
            return;
        };
        let Ok(br_border) = (unsafe { rt.CreateSolidColorBrush(&rgba(255, 255, 255, 0.12), None) }) else {
            return;
        };
        let Ok(br_red) = (unsafe { rt.CreateSolidColorBrush(&rgba(0xED, 0x1C, 0x24, 0.96), None) }) else {
            return;
        };
        let Ok(br_amber) = (unsafe { rt.CreateSolidColorBrush(&rgba(0xF5, 0x9E, 0x0B, 0.96), None) }) else {
            return;
        };
        let Ok(br_gray) = (unsafe { rt.CreateSolidColorBrush(&rgba(0x6B, 0x72, 0x80, 0.96), None) }) else {
            return;
        };
        let Ok(br_text) = (unsafe { rt.CreateSolidColorBrush(&rgba(244, 245, 248, 0.98), None) }) else {
            return;
        };
        let Ok(br_muted) = (unsafe { rt.CreateSolidColorBrush(&rgba(176, 180, 190, 0.88), None) }) else {
            return;
        };
        let Ok(br_knob) = (unsafe { rt.CreateSolidColorBrush(&rgba(255, 255, 255, 0.98), None) }) else {
            return;
        };

        let draw_text = |text: &str, fmt: &windows::Win32::Graphics::DirectWrite::IDWriteTextFormat, rect: DipRect, brush| {
            let w: Vec<u16> = text.encode_utf16().collect();
            unsafe {
                rt.DrawText(
                    &w,
                    fmt,
                    &to_d2d_rect(rect),
                    brush,
                    D2D1_DRAW_TEXT_OPTIONS_CLIP,
                    Default::default(),
                );
            }
        };

        let draw_toggle = |row: DipRect, on: bool, hovered: bool| {
            let rr = D2D1_ROUNDED_RECT {
                rect: to_d2d_rect(row),
                radiusX: 7.0,
                radiusY: 7.0,
            };
            unsafe {
                rt.FillRoundedRectangle(&rr, if hovered { &br_card_hover } else { &br_card });
            }
            let track = DipRect::new(row.right - 46.0, row.top + 8.0, 36.0, 20.0);
            let tr_rr = D2D1_ROUNDED_RECT {
                rect: to_d2d_rect(track),
                radiusX: 10.0,
                radiusY: 10.0,
            };
            unsafe {
                rt.FillRoundedRectangle(&tr_rr, if on { &br_red } else { &br_gray });
                let cx = if on { track.right - 10.0 } else { track.left + 10.0 };
                rt.FillEllipse(
                    &D2D1_ELLIPSE {
                        point: D2D_POINT_2F {
                            x: cx,
                            y: track.top + 10.0,
                        },
                        radiusX: 7.0,
                        radiusY: 7.0,
                    },
                    &br_knob,
                );
            }
        };

        unsafe {
            rt.BeginDraw();
            // Clear transparent so Win11 DWMSBT_TRANSIENTWINDOW Acrylic shines through cleanly
            rt.Clear(Some(&rgba(0, 0, 0, 0.0)));

            // Translucent dark tint + subtle 1px top AMD Red accent strip
            let bg = D2D1_ROUNDED_RECT {
                rect: to_d2d_rect(DipRect::new(0.5, 0.5, FLYOUT_WIDTH_DIP - 1.0, FLYOUT_HEIGHT_DIP - 1.0)),
                radiusX: 8.0,
                radiusY: 8.0,
            };
            rt.FillRoundedRectangle(&bg, &br_surface);
            rt.DrawRoundedRectangle(&bg, &br_border, 1.0, None);
            rt.FillRectangle(&to_d2d_rect(DipRect::new(16.0, 0.0, 48.0, 2.5)), &br_red);

            // Header: Status Dot + Title + Live Status Line
            let dot_brush = match snap.status {
                TrayStatus::ActiveRed => &br_red,
                TrayStatus::GameYieldAmber => &br_amber,
                TrayStatus::IdleGray => &br_gray,
            };
            rt.FillEllipse(
                &D2D1_ELLIPSE {
                    point: D2D_POINT_2F { x: 24.0, y: 25.0 },
                    radiusX: 4.5,
                    radiusY: 4.5,
                },
                dot_brush,
            );
            draw_text("RADEON VSR", &self.fmt_title, DipRect::new(36.0, 14.0, 130.0, 22.0), &br_text);
            let gpu_badge = snap.gpu.short_badge();
            draw_text(&gpu_badge, &self.fmt_sub, DipRect::new(168.0, 16.0, 144.0, 18.0), &br_muted);
            draw_text(
                &snap.status_line,
                &self.fmt_sub,
                DipRect::new(16.0, 38.0, 296.0, 20.0),
                &br_muted,
            );

            // Control 1: Master Toggle
            draw_toggle(
                RECT_MASTER_ROW,
                snap.config.enabled,
                self.hover == Some(UserAction::ToggleEnabled),
            );
            draw_text(
                "Super Resolution",
                &self.fmt_label,
                DipRect::new(28.0, RECT_MASTER_ROW.top, 200.0, 36.0),
                &br_text,
            );

            // Control 2: Quality (Auto / 1 / 2 / 3 / 4)
            draw_text("Quality", &self.fmt_sub, DipRect::new(18.0, 110.0, 120.0, 18.0), &br_muted);
            let q_items = [
                ("Auto", QualityMode::Auto),
                ("1", QualityMode::Q1),
                ("2", QualityMode::Q2),
                ("3", QualityMode::Q3),
                ("4", QualityMode::Q4),
            ];
            for ((label, mode), rect) in q_items.into_iter().zip(RECT_QUALITY_SEGMENTS) {
                let active = snap.config.quality == mode;
                let hovered = self.hover == Some(UserAction::SetQuality(mode));
                let rr = D2D1_ROUNDED_RECT {
                    rect: to_d2d_rect(rect),
                    radiusX: 6.0,
                    radiusY: 6.0,
                };
                rt.FillRoundedRectangle(
                    &rr,
                    if active {
                        &br_red
                    } else if hovered {
                        &br_card_hover
                    } else {
                        &br_card
                    },
                );
                draw_text(label, &self.fmt_pill, rect, if active { &br_text } else { &br_muted });
            }

            // Control 3: Video HDR (OLED ITM)
            draw_toggle(
                RECT_HDR_ROW,
                snap.config.video_hdr,
                self.hover == Some(UserAction::ToggleVideoHdr),
            );
            let hdr_label = if snap.display.hdr_active {
                format!("Video HDR ({:.0} nit OLED)", snap.display.max_luminance_nits)
            } else {
                "Video HDR (SDR Display)".to_string()
            };
            draw_text(
                &hdr_label,
                &self.fmt_label,
                DipRect::new(28.0, RECT_HDR_ROW.top, 224.0, 36.0),
                &br_text,
            );

            // Control 4: Watermark (Auto Toast / Subtle / Off)
            draw_text("Watermark", &self.fmt_sub, DipRect::new(18.0, 208.0, 120.0, 18.0), &br_muted);
            let wm_items = [
                ("Auto Toast", WatermarkMode::AutoToast),
                ("Subtle", WatermarkMode::Subtle),
                ("Off", WatermarkMode::Off),
            ];
            for ((label, mode), rect) in wm_items.into_iter().zip(RECT_WATERMARK_SEGMENTS) {
                let active = snap.config.watermark == mode;
                let hovered = self.hover == Some(UserAction::SetWatermark(mode));
                let rr = D2D1_ROUNDED_RECT {
                    rect: to_d2d_rect(rect),
                    radiusX: 6.0,
                    radiusY: 6.0,
                };
                rt.FillRoundedRectangle(
                    &rr,
                    if active {
                        &br_red
                    } else if hovered {
                        &br_card_hover
                    } else {
                        &br_card
                    },
                );
                draw_text(label, &self.fmt_pill, rect, if active { &br_text } else { &br_muted });
            }

            // Footer: Split-Screen Compare + Exit
            let split_rr = D2D1_ROUNDED_RECT {
                rect: to_d2d_rect(RECT_SPLIT_BTN),
                radiusX: 6.0,
                radiusY: 6.0,
            };
            rt.FillRoundedRectangle(
                &split_rr,
                if snap.split_screen {
                    &br_red
                } else if self.hover == Some(UserAction::ToggleSplitScreen) {
                    &br_card_hover
                } else {
                    &br_card
                },
            );
            let split_txt = format!("Split-Screen ({})", snap.config.split_screen_hotkey);
            draw_text(
                &split_txt,
                &self.fmt_pill,
                RECT_SPLIT_BTN,
                if snap.split_screen { &br_text } else { &br_muted },
            );

            // Footer Row 2: Launch at Startup + Restart + Exit
            let startup_rr = D2D1_ROUNDED_RECT {
                rect: to_d2d_rect(RECT_STARTUP_BTN),
                radiusX: 6.0,
                radiusY: 6.0,
            };
            rt.FillRoundedRectangle(
                &startup_rr,
                if snap.config.launch_at_startup {
                    &br_red
                } else if self.hover == Some(UserAction::ToggleLaunchAtStartup) {
                    &br_card_hover
                } else {
                    &br_card
                },
            );
            let startup_txt = if snap.config.launch_at_startup {
                "Win Startup: On"
            } else {
                "Win Startup: Off"
            };
            draw_text(
                startup_txt,
                &self.fmt_pill,
                RECT_STARTUP_BTN,
                if snap.config.launch_at_startup {
                    &br_text
                } else {
                    &br_muted
                },
            );

            let restart_rr = D2D1_ROUNDED_RECT {
                rect: to_d2d_rect(RECT_RESTART_BTN),
                radiusX: 6.0,
                radiusY: 6.0,
            };
            rt.FillRoundedRectangle(
                &restart_rr,
                if self.hover == Some(UserAction::Restart) {
                    &br_card_hover
                } else {
                    &br_card
                },
            );
            draw_text("Restart", &self.fmt_pill, RECT_RESTART_BTN, &br_muted);

            let exit_rr = D2D1_ROUNDED_RECT {
                rect: to_d2d_rect(RECT_EXIT_BTN),
                radiusX: 6.0,
                radiusY: 6.0,
            };
            rt.FillRoundedRectangle(
                &exit_rr,
                if self.hover == Some(UserAction::Quit) {
                    &br_card_hover
                } else {
                    &br_card
                },
            );
            draw_text("Exit", &self.fmt_pill, RECT_EXIT_BTN, &br_muted);

            if rt.EndDraw(None, None).is_err() {
                self.target = None;
            }
        }
    }
}

#[cfg(windows)]
unsafe extern "system" fn flyout_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    use windows::Win32::Graphics::Gdi::{BeginPaint, EndPaint, InvalidateRect, PAINTSTRUCT};
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::WindowsAndMessaging::{
        DefWindowProcW, DestroyWindow, GWLP_USERDATA, GetWindowLongPtrW, SetWindowLongPtrW,
        WA_INACTIVE, WM_ACTIVATE, WM_DESTROY, WM_KEYDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT,
    };

    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut FlyoutRenderState;

    match msg {
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            unsafe { BeginPaint(hwnd, &mut ps) };
            if !state_ptr.is_null() {
                let st = unsafe { &mut *state_ptr };
                st.paint(hwnd);
            }
            unsafe {
                let _ = EndPaint(hwnd, &ps);
            }
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            if !state_ptr.is_null() {
                let st = unsafe { &mut *state_ptr };
                let dpi_scale = unsafe { GetDpiForWindow(hwnd) }.max(96) as f32 / 96.0;
                let x = ((lparam.0 & 0xFFFF) as i16) as f32 / dpi_scale;
                let y = (((lparam.0 >> 16) & 0xFFFF) as i16) as f32 / dpi_scale;
                let next_hover = hit_test_flyout(x, y);
                if st.hover != next_hover {
                    st.hover = next_hover;
                    unsafe {
                        let _ = InvalidateRect(Some(hwnd), None, false);
                    }
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            if !state_ptr.is_null() {
                let st = unsafe { &mut *state_ptr };
                let dpi_scale = unsafe { GetDpiForWindow(hwnd) }.max(96) as f32 / 96.0;
                let x = ((lparam.0 & 0xFFFF) as i16) as f32 / dpi_scale;
                let y = (((lparam.0 >> 16) & 0xFFFF) as i16) as f32 / dpi_scale;
                if let Some(action) = hit_test_flyout(x, y) {
                    let is_quit = action == UserAction::Quit;
                    let _ = st.events_tx.send(OrchestratorEvent::UserAction(action));
                    if is_quit {
                        unsafe {
                            let _ = DestroyWindow(hwnd);
                        }
                    } else {
                        unsafe {
                            let _ = InvalidateRect(Some(hwnd), None, false);
                        }
                    }
                }
            }
            LRESULT(0)
        }
        WM_KEYDOWN => {
            if wparam.0 == 0x1B {
                // VK_ESCAPE closes flyout and frees D2D/DirectWrite resources immediately
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
            }
            LRESULT(0)
        }
        WM_ACTIVATE => {
            if (wparam.0 & 0xFFFF) as u32 == WA_INACTIVE {
                // Clicking outside destroys flyout -> drops ALL D2D/DirectWrite GPU resources!
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            if !state_ptr.is_null() {
                unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0) };
                let st = unsafe { Box::from_raw(state_ptr) };
                // Clear flyout_hwnd slot on parent tray window state
                let tray_ptr =
                    unsafe { GetWindowLongPtrW(st.tray_hwnd, GWLP_USERDATA) } as *mut TrayWindowState;
                if !tray_ptr.is_null() {
                    let tray_state = unsafe { &mut *tray_ptr };
                    if tray_state.flyout_hwnd == Some(hwnd) {
                        tray_state.flyout_hwnd = None;
                    }
                }
                // `st` drops here -> releases ID2D1HwndRenderTarget, ID2D1Factory, IDWriteFactory!
            }
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

#[cfg(windows)]
fn toggle_acrylic_flyout(tray_hwnd: HWND, state: &mut TrayWindowState) {
    use windows::Win32::Graphics::Dwm::{
        DWM_SYSTEMBACKDROP_TYPE, DWM_WINDOW_CORNER_PREFERENCE, DWMSBT_TRANSIENTWINDOW,
        DWMWA_SYSTEMBACKDROP_TYPE, DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE,
        DWMWCP_ROUND, DwmExtendFrameIntoClientArea, DwmSetWindowAttribute,
    };
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Controls::MARGINS;
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, GWLP_USERDATA, GetCursorPos, RegisterClassExW,
        SW_SHOW, SetForegroundWindow, SetWindowLongPtrW, SetWindowPos, ShowWindow, WNDCLASSEXW,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
    };
    use windows::core::PCWSTR;

    // If already open, close and immediately free all Direct2D/DirectWrite resources
    if let Some(existing) = state.flyout_hwnd.take() {
        unsafe {
            let _ = DestroyWindow(existing);
        }
        return;
    }

    let render_state = match FlyoutRenderState::create(
        state.shared.clone(),
        state.events_tx.clone(),
        tray_hwnd,
    ) {
        Ok(s) => s,
        Err(err) => {
            warn!(error = %err, "Direct2D flyout init failed; falling back to dark Win32 menu");
            show_dark_tray_menu(tray_hwnd, state);
            return;
        }
    };

    let hinst = unsafe { GetModuleHandleW(PCWSTR::null()) }.unwrap_or_default();
    let class_name = to_wide_null("RadeonVSRAcrylicFlyoutClass");
    let wc = WNDCLASSEXW {
        cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
        lpfnWndProc: Some(flyout_wnd_proc),
        hInstance: hinst.into(),
        lpszClassName: PCWSTR(class_name.as_ptr()),
        ..Default::default()
    };
    unsafe { RegisterClassExW(&wc) };

    let mut pt = POINT::default();
    let _ = unsafe { GetCursorPos(&mut pt) };
    let hmon = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) };
    let mut mi = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    let _ = unsafe { GetMonitorInfoW(hmon, &mut mi) };

    let Ok(hwnd) = (unsafe {
        CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
            PCWSTR(class_name.as_ptr()),
            PCWSTR::null(),
            WS_POPUP,
            0,
            0,
            FLYOUT_WIDTH_DIP as i32,
            FLYOUT_HEIGHT_DIP as i32,
            None,
            None,
            Some(hinst.into()),
            None,
        )
    }) else {
        return;
    };

    let dpi_scale = unsafe { GetDpiForWindow(hwnd) }.max(96) as f32 / 96.0;
    let phys_w = (FLYOUT_WIDTH_DIP * dpi_scale).round() as i32;
    let phys_h = (FLYOUT_HEIGHT_DIP * dpi_scale).round() as i32;
    let (x, y) = compute_flyout_position(
        (pt.x, pt.y),
        (phys_w, phys_h),
        (mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom),
    );

    // Apply Windows 11 Dark Mode + Rounded Corners + DWMSBT_TRANSIENTWINDOW Acrylic backdrop
    let dark: i32 = 1;
    let corner: DWM_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND;
    let backdrop: DWM_SYSTEMBACKDROP_TYPE = DWMSBT_TRANSIENTWINDOW;
    let margins = MARGINS {
        cxLeftWidth: -1,
        cxRightWidth: -1,
        cyTopHeight: -1,
        cyBottomHeight: -1,
    };
    unsafe {
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&dark as *const i32).cast(),
            std::mem::size_of::<i32>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&corner as *const DWM_WINDOW_CORNER_PREFERENCE).cast(),
            std::mem::size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_SYSTEMBACKDROP_TYPE,
            (&backdrop as *const DWM_SYSTEMBACKDROP_TYPE).cast(),
            std::mem::size_of::<DWM_SYSTEMBACKDROP_TYPE>() as u32,
        );
        let _ = DwmExtendFrameIntoClientArea(hwnd, &margins);

        let raw_state = Box::into_raw(Box::new(render_state));
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, raw_state as isize);
        let _ = SetWindowPos(hwnd, None, x, y, phys_w, phys_h, Default::default());
        let _ = ShowWindow(hwnd, SW_SHOW);
        let _ = SetForegroundWindow(hwnd);
    }
    state.flyout_hwnd = Some(hwnd);
}

#[cfg(windows)]
fn enable_win11_dark_menus() {
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::PCWSTR;

    let dll_name = to_wide_null("uxtheme.dll");
    let Ok(hmod) = (unsafe { LoadLibraryW(PCWSTR(dll_name.as_ptr())) }) else {
        return;
    };
    let set_mode = unsafe { GetProcAddress(hmod, windows::core::PCSTR(135usize as *const u8)) };
    if let Some(f) = set_mode {
        let func: extern "system" fn(i32) -> i32 = unsafe { std::mem::transmute(f) };
        let _ = func(1);
    }
    let flush = unsafe { GetProcAddress(hmod, windows::core::PCSTR(136usize as *const u8)) };
    if let Some(f) = flush {
        let func: extern "system" fn() = unsafe { std::mem::transmute(f) };
        func();
    }
}

#[cfg(windows)]
fn create_procedural_tray_icon(
    r: u8,
    g: u8,
    b: u8,
) -> Option<windows::Win32::UI::WindowsAndMessaging::HICON> {
    use windows::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateBitmap, CreateDIBSection, DIB_RGB_COLORS,
        DeleteObject, HGDIOBJ,
    };
    use windows::Win32::UI::WindowsAndMessaging::{CreateIconIndirect, ICONINFO};

    const SIZE: i32 = 32;
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: SIZE,
            biHeight: -SIZE,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };

    let mut bits_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let color_bmp = unsafe {
        CreateDIBSection(None, &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0)
    }
    .ok()?;
    if bits_ptr.is_null() {
        unsafe {
            let _ = DeleteObject(HGDIOBJ(color_bmp.0));
        }
        return None;
    }

    let pixels = unsafe {
        std::slice::from_raw_parts_mut(bits_ptr.cast::<u8>(), (SIZE * SIZE * 4) as usize)
    };

    let center = (SIZE as f32 - 1.0) * 0.5;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let idx = ((y * SIZE + x) * 4) as usize;
            let dx = (x as f32 - center).abs();
            let dy = (y as f32 - center).abs();

            let in_rounded = (dx <= 13.5 && dy <= 13.5)
                && (dx <= 10.0 || dy <= 10.0 || ((dx - 10.0).hypot(dy - 10.0) <= 3.8));
            let in_border = in_rounded && (dx >= 11.5 || dy >= 11.5);
            let diamond = (dx + dy) <= 8.5;
            let inner_cut = (dx + dy) <= 4.0;

            let (pr, pg, pb, pa) = if !in_rounded {
                (0u8, 0u8, 0u8, 0u8)
            } else if in_border {
                (20, 20, 24, 255)
            } else if diamond && !inner_cut {
                (245, 247, 250, 255)
            } else {
                (r, g, b, 255)
            };

            let a_f = f32::from(pa) / 255.0;
            pixels[idx] = (f32::from(pb) * a_f) as u8;
            pixels[idx + 1] = (f32::from(pg) * a_f) as u8;
            pixels[idx + 2] = (f32::from(pr) * a_f) as u8;
            pixels[idx + 3] = pa;
        }
    }

    let mask_bmp = unsafe { CreateBitmap(SIZE, SIZE, 1, 1, None) };
    let icon_info = ICONINFO {
        fIcon: windows::core::BOOL(1),
        xHotspot: 0,
        yHotspot: 0,
        hbmMask: mask_bmp,
        hbmColor: color_bmp,
    };

    let hicon = unsafe { CreateIconIndirect(&icon_info) }.ok();
    unsafe {
        let _ = DeleteObject(HGDIOBJ(color_bmp.0));
        let _ = DeleteObject(HGDIOBJ(mask_bmp.0));
    }
    hicon
}

#[cfg(windows)]
fn apply_tray_icon(
    hwnd: HWND,
    state: &TrayWindowState,
    action: windows::Win32::UI::Shell::NOTIFY_ICON_MESSAGE,
) {
    use windows::Win32::UI::Shell::{
        NIF_ICON, NIF_MESSAGE, NIF_TIP, NOTIFYICONDATAW, NOTIFYICONDATAW_0, NOTIFYICON_VERSION_4,
        Shell_NotifyIconW,
    };

    let snapshot = state
        .shared
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| TraySnapshot {
            status: TrayStatus::IdleGray,
            status_line: "Idle".to_string(),
            config: Default::default(),
            display: Default::default(),
            gpu: Default::default(),
            split_screen: false,
            game_yield_active: false,
        });

    let icon = match snapshot.status {
        TrayStatus::ActiveRed => state.icon_red,
        TrayStatus::GameYieldAmber => state.icon_amber,
        TrayStatus::IdleGray => state.icon_gray,
    };

    let tip = format!("Radeon VSR — {}", snapshot.status_line);
    let mut tip_buf = [0u16; 128];
    for (dst, src) in tip_buf.iter_mut().take(127).zip(tip.encode_utf16()) {
        *dst = src;
    }

    let nid = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_ICON_UID,
        uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
        uCallbackMessage: WM_TRAY_CALLBACK,
        hIcon: icon,
        szTip: tip_buf,
        Anonymous: NOTIFYICONDATAW_0 {
            uVersion: NOTIFYICON_VERSION_4,
        },
        ..Default::default()
    };

    unsafe {
        let _ = Shell_NotifyIconW(action, &nid);
    }
}

#[cfg(windows)]
fn show_dark_tray_menu(hwnd: HWND, state: &TrayWindowState) {
    use windows::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreatePopupMenu, DestroyMenu, GetCursorPos, MF_CHECKED, MF_GRAYED, MF_POPUP,
        MF_SEPARATOR, MF_STRING, MF_UNCHECKED, SetForegroundWindow, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
        TPM_RETURNCMD, TPM_RIGHTBUTTON, TrackPopupMenuEx,
    };
    use windows::core::PCWSTR;

    let Ok(snapshot) = state.shared.lock().map(|s| s.clone()) else {
        return;
    };
    let Ok(menu) = (unsafe { CreatePopupMenu() }) else {
        return;
    };

    let append_str = |m, flags, id: usize, text: &str| {
        let w = to_wide_null(text);
        unsafe {
            let _ = AppendMenuW(m, flags, id, PCWSTR(w.as_ptr()));
        }
    };

    append_str(
        menu,
        MF_STRING | MF_GRAYED,
        0,
        &format!("Radeon VSR  •  {}", snapshot.status_line),
    );
    unsafe {
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
    }

    append_str(
        menu,
        MF_STRING | if snapshot.config.enabled { MF_CHECKED } else { MF_UNCHECKED },
        CMD_TOGGLE_ENABLED,
        "Super Resolution (Enabled)",
    );

    if let Ok(q_menu) = unsafe { CreatePopupMenu() } {
        let q = snapshot.config.quality;
        append_str(
            q_menu,
            MF_STRING | if q == QualityMode::Auto { MF_CHECKED } else { MF_UNCHECKED },
            CMD_QUALITY_AUTO,
            "Auto (Recommended)",
        );
        append_str(
            q_menu,
            MF_STRING | if q == QualityMode::Q1 { MF_CHECKED } else { MF_UNCHECKED },
            CMD_QUALITY_1,
            "1 — Eco",
        );
        append_str(
            q_menu,
            MF_STRING | if q == QualityMode::Q2 { MF_CHECKED } else { MF_UNCHECKED },
            CMD_QUALITY_2,
            "2 — Balanced",
        );
        append_str(
            q_menu,
            MF_STRING | if q == QualityMode::Q3 { MF_CHECKED } else { MF_UNCHECKED },
            CMD_QUALITY_3,
            "3 — High",
        );
        append_str(
            q_menu,
            MF_STRING | if q == QualityMode::Q4 { MF_CHECKED } else { MF_UNCHECKED },
            CMD_QUALITY_4,
            "4 — Ultra",
        );
        let q_label = match q {
            QualityMode::Auto => "Quality: Auto",
            QualityMode::Q1 => "Quality: 1 (Eco)",
            QualityMode::Q2 => "Quality: 2 (Balanced)",
            QualityMode::Q3 => "Quality: 3 (High)",
            QualityMode::Q4 => "Quality: 4 (Ultra)",
        };
        append_str(menu, MF_POPUP, q_menu.0 as usize, q_label);
    }

    let hdr_label = if snapshot.display.hdr_active {
        format!(
            "Video HDR (OLED ITM • {:.0} nit)",
            snapshot.display.max_luminance_nits
        )
    } else {
        "Video HDR (SDR Display)".to_string()
    };
    append_str(
        menu,
        MF_STRING | if snapshot.config.video_hdr { MF_CHECKED } else { MF_UNCHECKED },
        CMD_TOGGLE_HDR,
        &hdr_label,
    );

    if let Ok(wm_menu) = unsafe { CreatePopupMenu() } {
        let wm = snapshot.config.watermark;
        append_str(
            wm_menu,
            MF_STRING | if wm == WatermarkMode::AutoToast { MF_CHECKED } else { MF_UNCHECKED },
            CMD_WM_AUTO_TOAST,
            "Auto Toast (3.5s)",
        );
        append_str(
            wm_menu,
            MF_STRING | if wm == WatermarkMode::Subtle { MF_CHECKED } else { MF_UNCHECKED },
            CMD_WM_SUBTLE,
            "Subtle (OLED Safe, Pixel-Shift)",
        );
        append_str(
            wm_menu,
            MF_STRING | if wm == WatermarkMode::Off { MF_CHECKED } else { MF_UNCHECKED },
            CMD_WM_OFF,
            "Off",
        );
        append_str(menu, MF_POPUP, wm_menu.0 as usize, "Watermark");
    }

    unsafe {
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
    }

    let split_label = format!(
        "Split-Screen Compare ({})",
        snapshot.config.split_screen_hotkey
    );
    append_str(
        menu,
        MF_STRING | if snapshot.split_screen { MF_CHECKED } else { MF_UNCHECKED },
        CMD_TOGGLE_SPLIT_SCREEN,
        &split_label,
    );
    append_str(
        menu,
        MF_STRING
            | if snapshot.config.launch_at_startup {
                MF_CHECKED
            } else {
                MF_UNCHECKED
            },
        CMD_TOGGLE_STARTUP,
        "Launch at Windows Startup",
    );
    unsafe {
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
    }
    append_str(menu, MF_STRING, CMD_RESTART, "Restart Radeon VSR");
    append_str(menu, MF_STRING, CMD_EXIT, "Exit Radeon VSR");

    let mut pt = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
    }

    let cmd = unsafe {
        TrackPopupMenuEx(
            menu,
            (TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON | TPM_RETURNCMD).0,
            pt.x,
            pt.y,
            hwnd,
            None,
        )
    };
    unsafe {
        let _ = DestroyMenu(menu);
    }

    let action = match cmd.0 as usize {
        CMD_TOGGLE_ENABLED => Some(UserAction::ToggleEnabled),
        CMD_QUALITY_AUTO => Some(UserAction::SetQuality(QualityMode::Auto)),
        CMD_QUALITY_1 => Some(UserAction::SetQuality(QualityMode::Q1)),
        CMD_QUALITY_2 => Some(UserAction::SetQuality(QualityMode::Q2)),
        CMD_QUALITY_3 => Some(UserAction::SetQuality(QualityMode::Q3)),
        CMD_QUALITY_4 => Some(UserAction::SetQuality(QualityMode::Q4)),
        CMD_TOGGLE_HDR => Some(UserAction::ToggleVideoHdr),
        CMD_WM_AUTO_TOAST => Some(UserAction::SetWatermark(WatermarkMode::AutoToast)),
        CMD_WM_SUBTLE => Some(UserAction::SetWatermark(WatermarkMode::Subtle)),
        CMD_WM_OFF => Some(UserAction::SetWatermark(WatermarkMode::Off)),
        CMD_TOGGLE_SPLIT_SCREEN => Some(UserAction::ToggleSplitScreen),
        CMD_TOGGLE_STARTUP => Some(UserAction::ToggleLaunchAtStartup),
        CMD_RESTART => Some(UserAction::Restart),
        CMD_EXIT => Some(UserAction::Quit),
        _ => None,
    };

    if let Some(a) = action {
        let _ = state.events_tx.send(OrchestratorEvent::UserAction(a));
    }
}

#[cfg(windows)]
unsafe extern "system" fn win_event_proc(
    _hook: windows::Win32::UI::Accessibility::HWINEVENTHOOK,
    _event: u32,
    _hwnd: HWND,
    _id_object: i32,
    _id_child: i32,
    _id_event_thread: u32,
    _dwms_event_time: u32,
) {
    // Strictly WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS (zero DLL injection).
}

#[cfg(windows)]
unsafe extern "system" fn tray_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    use windows::Win32::Graphics::Gdi::InvalidateRect;
    use windows::Win32::UI::Shell::NIM_MODIFY;
    use windows::Win32::UI::WindowsAndMessaging::{
        DefWindowProcW, DestroyWindow, GWLP_USERDATA, GetWindowLongPtrW, PostQuitMessage,
        WM_CONTEXTMENU, WM_DESTROY, WM_DISPLAYCHANGE, WM_HOTKEY, WM_LBUTTONUP, WM_RBUTTONUP,
    };

    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut TrayWindowState;

    match msg {
        WM_TRAY_CALLBACK => {
            let low = (lparam.0 & 0xFFFF) as u32;
            if !state_ptr.is_null() {
                let state = unsafe { &mut *state_ptr };
                if low == WM_LBUTTONUP {
                    toggle_acrylic_flyout(hwnd, state);
                } else if low == WM_RBUTTONUP || low == WM_CONTEXTMENU {
                    show_dark_tray_menu(hwnd, state);
                }
            }
            LRESULT(0)
        }
        WM_UPDATE_TRAY_STATE => {
            if !state_ptr.is_null() {
                let state = unsafe { &*state_ptr };
                apply_tray_icon(hwnd, state, NIM_MODIFY);
                if let Some(flyout) = state.flyout_hwnd {
                    unsafe {
                        let _ = InvalidateRect(Some(flyout), None, false);
                    }
                }
            }
            LRESULT(0)
        }
        WM_HOTKEY => {
            if wparam.0 as i32 == HOTKEY_SPLIT_SCREEN_ID && !state_ptr.is_null() {
                let state = unsafe { &*state_ptr };
                info!("Split-Screen hotkey triggered");
                let _ = state
                    .events_tx
                    .send(OrchestratorEvent::UserAction(UserAction::ToggleSplitScreen));
            }
            LRESULT(0)
        }
        WM_DISPLAYCHANGE => {
            if !state_ptr.is_null() {
                let state = unsafe { &*state_ptr };
                info!("WM_DISPLAYCHANGE received (e.g., Win+Alt+B HDR toggle); refreshing DXGI");
                let _ = state.display_refresh_tx.send(());
            }
            LRESULT(0)
        }
        WM_REQUEST_QUIT => {
            if !state_ptr.is_null() {
                let state = unsafe { &mut *state_ptr };
                if let Some(flyout) = state.flyout_hwnd.take() {
                    unsafe {
                        let _ = DestroyWindow(flyout);
                    }
                }
            }
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

/// Spawns the Win32 Tray UI + Adrenalin Direct2D Acrylic Flyout, `WM_DISPLAYCHANGE` listener,
/// `WINEVENT_OUTOFCONTEXT` hook, and configurable global Split-Screen hotkey on a dedicated OS thread.
#[cfg(windows)]
pub fn spawn_tray_thread(
    initial_snapshot: TraySnapshot,
    events_tx: mpsc::UnboundedSender<OrchestratorEvent>,
    display_refresh_tx: mpsc::UnboundedSender<()>,
) -> (TrayController, std::thread::JoinHandle<()>) {
    let shared = Arc::new(Mutex::new(initial_snapshot.clone()));
    let hwnd_slot: Arc<Mutex<Option<isize>>> = Arc::new(Mutex::new(None));

    let controller = TrayController {
        shared: shared.clone(),
        hwnd: hwnd_slot.clone(),
    };

    let hotkey_str = initial_snapshot.config.split_screen_hotkey.clone();

    let handle = std::thread::Builder::new()
        .name("radeon-vsr-tray".to_string())
        .spawn(move || {
            use windows::Win32::System::LibraryLoader::GetModuleHandleW;
            use windows::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent};
            use windows::Win32::UI::Input::KeyboardAndMouse::{
                HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN,
                RegisterHotKey, UnregisterHotKey,
            };
            use windows::Win32::UI::Shell::{
                NIM_ADD, NIM_DELETE, NIM_SETVERSION, NOTIFYICONDATAW, NOTIFYICONDATAW_0,
                NOTIFYICON_VERSION_4, Shell_NotifyIconW,
            };
            use windows::Win32::UI::WindowsAndMessaging::{
                CreateWindowExW, DestroyIcon, DispatchMessageW, EVENT_SYSTEM_FOREGROUND,
                GWLP_USERDATA, GetMessageW, MSG, RegisterClassExW, SetWindowLongPtrW,
                TranslateMessage, WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS, WNDCLASSEXW,
                WS_EX_TOOLWINDOW, WS_OVERLAPPED,
            };
            use windows::core::PCWSTR;

            enable_win11_dark_menus();

            let hinstance = unsafe { GetModuleHandleW(PCWSTR::null()) }.unwrap_or_default();
            let class_name = to_wide_null("RadeonVSRTrayWindowClass");

            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(tray_wnd_proc),
                hInstance: hinstance.into(),
                lpszClassName: PCWSTR(class_name.as_ptr()),
                ..Default::default()
            };
            unsafe { RegisterClassExW(&wc) };

            let title = to_wide_null("Radeon VSR");
            let hwnd = match unsafe {
                CreateWindowExW(
                    WS_EX_TOOLWINDOW,
                    PCWSTR(class_name.as_ptr()),
                    PCWSTR(title.as_ptr()),
                    WS_OVERLAPPED,
                    0,
                    0,
                    0,
                    0,
                    None,
                    None,
                    Some(hinstance.into()),
                    None,
                )
            } {
                Ok(h) => h,
                Err(err) => {
                    warn!(error = %err, "Failed to create Win32 tray window");
                    return;
                }
            };

            if let Ok(mut slot) = hwnd_slot.lock() {
                *slot = Some(hwnd.0 as isize);
            }

            let icon_red = create_procedural_tray_icon(0xED, 0x1C, 0x24).unwrap_or_default();
            let icon_amber = create_procedural_tray_icon(0xF5, 0x9E, 0x0B).unwrap_or_default();
            let icon_gray = create_procedural_tray_icon(0x6B, 0x72, 0x80).unwrap_or_default();

            let mut hotkey_registered = false;
            match parse_hotkey(&hotkey_str) {
                Ok(spec) => {
                    let mut mods = MOD_NOREPEAT;
                    if spec.alt {
                        mods |= MOD_ALT;
                    }
                    if spec.ctrl {
                        mods |= MOD_CONTROL;
                    }
                    if spec.shift {
                        mods |= MOD_SHIFT;
                    }
                    if spec.win {
                        mods |= MOD_WIN;
                    }
                    match unsafe {
                        RegisterHotKey(
                            Some(hwnd),
                            HOTKEY_SPLIT_SCREEN_ID,
                            HOT_KEY_MODIFIERS(mods.0),
                            spec.vk_code,
                        )
                    } {
                        Ok(()) => {
                            hotkey_registered = true;
                            info!(hotkey = hotkey_str, "Global Split-Screen hotkey registered");
                        }
                        Err(err) => {
                            warn!(
                                hotkey = hotkey_str,
                                error = %err,
                                "Hotkey already in use by another app; continuing gracefully without global hotkey"
                            );
                        }
                    }
                }
                Err(err) => {
                    warn!(hotkey = hotkey_str, error = %err, "Invalid hotkey in config.toml; skipped");
                }
            }

            let win_hook = unsafe {
                SetWinEventHook(
                    EVENT_SYSTEM_FOREGROUND,
                    EVENT_SYSTEM_FOREGROUND,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                )
            };

            let state_box = Box::new(TrayWindowState {
                shared,
                events_tx,
                display_refresh_tx,
                icon_red,
                icon_amber,
                icon_gray,
                hotkey_registered,
                flyout_hwnd: None,
            });
            let state_raw = Box::into_raw(state_box);
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_raw as isize);
            }

            let state_ref = unsafe { &*state_raw };
            apply_tray_icon(hwnd, state_ref, NIM_ADD);
            let ver_nid = NOTIFYICONDATAW {
                cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: hwnd,
                uID: TRAY_ICON_UID,
                Anonymous: NOTIFYICONDATAW_0 {
                    uVersion: NOTIFYICON_VERSION_4,
                },
                ..Default::default()
            };
            unsafe {
                let _ = Shell_NotifyIconW(NIM_SETVERSION, &ver_nid);
            }

            let mut msg = MSG::default();
            while unsafe { GetMessageW(&mut msg, None, 0, 0) }.as_bool() {
                unsafe {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }

            let del_nid = NOTIFYICONDATAW {
                cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: hwnd,
                uID: TRAY_ICON_UID,
                ..Default::default()
            };
            unsafe {
                let _ = Shell_NotifyIconW(NIM_DELETE, &del_nid);
                if !win_hook.is_invalid() {
                    let _ = UnhookWinEvent(win_hook);
                }
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            }

            let state_owned = unsafe { Box::from_raw(state_raw) };
            if state_owned.hotkey_registered {
                unsafe {
                    let _ = UnregisterHotKey(Some(hwnd), HOTKEY_SPLIT_SCREEN_ID);
                }
            }
            unsafe {
                if !state_owned.icon_red.is_invalid() {
                    let _ = DestroyIcon(state_owned.icon_red);
                }
                if !state_owned.icon_amber.is_invalid() {
                    let _ = DestroyIcon(state_owned.icon_amber);
                }
                if !state_owned.icon_gray.is_invalid() {
                    let _ = DestroyIcon(state_owned.icon_gray);
                }
            }
            if let Ok(mut slot) = hwnd_slot.lock() {
                *slot = None;
            }
        })
        .expect("failed to spawn Win32 tray thread");

    (controller, handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flyout_hit_test_maps_all_4_controls_and_footer_accurately() {
        // Control 1: Master Toggle
        assert_eq!(hit_test_flyout(100.0, 82.0), Some(UserAction::ToggleEnabled));
        // Control 2: Quality (Auto / 1 / 2 / 3 / 4)
        assert_eq!(hit_test_flyout(40.0, 142.0), Some(UserAction::SetQuality(QualityMode::Auto)));
        assert_eq!(hit_test_flyout(110.0, 142.0), Some(UserAction::SetQuality(QualityMode::Q1)));
        assert_eq!(hit_test_flyout(170.0, 142.0), Some(UserAction::SetQuality(QualityMode::Q2)));
        assert_eq!(hit_test_flyout(225.0, 142.0), Some(UserAction::SetQuality(QualityMode::Q3)));
        assert_eq!(hit_test_flyout(280.0, 142.0), Some(UserAction::SetQuality(QualityMode::Q4)));
        // Control 3: Video HDR
        assert_eq!(hit_test_flyout(150.0, 184.0), Some(UserAction::ToggleVideoHdr));
        // Control 4: Watermark (Auto Toast / Subtle / Off)
        assert_eq!(
            hit_test_flyout(50.0, 240.0),
            Some(UserAction::SetWatermark(WatermarkMode::AutoToast))
        );
        assert_eq!(
            hit_test_flyout(160.0, 240.0),
            Some(UserAction::SetWatermark(WatermarkMode::Subtle))
        );
        assert_eq!(
            hit_test_flyout(260.0, 240.0),
            Some(UserAction::SetWatermark(WatermarkMode::Off))
        );
        // Footer: Split-Screen + Startup + Restart + Exit
        assert_eq!(hit_test_flyout(100.0, 280.0), Some(UserAction::ToggleSplitScreen));
        assert_eq!(hit_test_flyout(60.0, 315.0), Some(UserAction::ToggleLaunchAtStartup));
        assert_eq!(hit_test_flyout(190.0, 315.0), Some(UserAction::Restart));
        assert_eq!(hit_test_flyout(275.0, 315.0), Some(UserAction::Quit));
        // Header dead zone -> None
        assert_eq!(hit_test_flyout(100.0, 20.0), None);
    }

    #[test]
    fn flyout_position_clamps_inside_monitor_work_area() {
        // Near bottom-right tray corner on 3840x2160 monitor
        let (x, y) = compute_flyout_position((3810, 2120), (492, 462), (0, 0, 3840, 2100));
        assert!(x >= 10 && x + 492 <= 3830);
        assert!(y >= 10 && y + 462 <= 2120);
    }
}
