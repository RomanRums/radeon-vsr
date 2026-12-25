use crate::orchestrator::OrchestratorEvent;
use crate::overlay::is_telegram_media_viewer;
use radeon_vsr_core::pdh_parser::{
    BROWSER_PROCESSES, GpuUtilizationSummary, PdhEngineSample, aggregate_gpu_utilization,
    parse_pdh_instance,
};
use radeon_vsr_core::protocol::DisplayHdrInfo;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

/// Queries display HDR capabilities (`IDXGIOutput6::GetDesc1`) and real SDR White Level
/// (`DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL`), checking `IDXGIFactory6::IsCurrent()`.
#[cfg(windows)]
pub struct DxgiDisplayMonitor {
    factory: Option<windows::Win32::Graphics::Dxgi::IDXGIFactory6>,
}

#[cfg(windows)]
impl DxgiDisplayMonitor {
    pub fn new() -> Self {
        Self { factory: None }
    }

    pub fn query_primary_display_hdr(&mut self) -> DisplayHdrInfo {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6, IDXGIOutput6,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        use windows::core::Interface;

        let needs_recreate = match &self.factory {
            Some(f) => !unsafe { f.IsCurrent() }.as_bool(),
            None => true,
        };
        if needs_recreate {
            match unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) } {
                Ok(f) => self.factory = Some(f),
                Err(err) => {
                    warn!(error = %err, "CreateDXGIFactory2 failed");
                    return DisplayHdrInfo::default();
                }
            }
        }

        let Some(factory) = &self.factory else {
            return DisplayHdrInfo::default();
        };

        let sdr_white_map = query_all_sdr_white_levels();
        let mut best: Option<DisplayHdrInfo> = None;

        let mut adapter_idx = 0u32;
        while let Ok(adapter) = unsafe { factory.EnumAdapters1(adapter_idx) } {
            adapter_idx += 1;
            let mut output_idx = 0u32;
            while let Ok(output) = unsafe { adapter.EnumOutputs(output_idx) } {
                output_idx += 1;
                let Ok(output6) = output.cast::<IDXGIOutput6>() else {
                    continue;
                };
                let Ok(desc) = (unsafe { output6.GetDesc1() }) else {
                    continue;
                };
                if !desc.AttachedToDesktop.as_bool() {
                    continue;
                }

                let device_name = utf16_slice_to_string(&desc.DeviceName);
                let hdr_active = desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
                let max_lum = if desc.MaxLuminance > 1.0 {
                    desc.MaxLuminance
                } else if hdr_active {
                    1000.0
                } else {
                    200.0
                };
                let min_lum = desc.MinLuminance.max(0.0);
                let sdr_white = sdr_white_map
                    .get(&device_name)
                    .copied()
                    .unwrap_or(200.0);

                let candidate = DisplayHdrInfo {
                    hdr_active,
                    max_luminance_nits: max_lum,
                    min_luminance_nits: min_lum,
                    sdr_white_nits: sdr_white,
                };

                // Prefer an HDR-active display (user's OLED monitor) or primary monitor at (0,0)
                let is_primary = desc.DesktopCoordinates.left == 0 && desc.DesktopCoordinates.top == 0;
                match &best {
                    None => best = Some(candidate),
                    Some(prev) => {
                        if (candidate.hdr_active && !prev.hdr_active)
                            || (candidate.hdr_active == prev.hdr_active && is_primary)
                        {
                            best = Some(candidate);
                        }
                    }
                }
            }
        }

        best.unwrap_or_default()
    }
}

#[cfg(windows)]
fn query_all_sdr_white_levels() -> HashMap<String, f32> {
    use windows::Win32::Devices::Display::{
        DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
        DISPLAYCONFIG_DEVICE_INFO_HEADER, DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO,
        DISPLAYCONFIG_SDR_WHITE_LEVEL, DISPLAYCONFIG_SOURCE_DEVICE_NAME, DisplayConfigGetDeviceInfo,
        GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS, QueryDisplayConfig,
    };
    use windows::Win32::Foundation::ERROR_SUCCESS;

    let mut result = HashMap::new();
    let mut path_count = 0u32;
    let mut mode_count = 0u32;

    let size_status = unsafe {
        GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut path_count, &mut mode_count)
    };
    if size_status != ERROR_SUCCESS || path_count == 0 {
        return result;
    }

    let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); path_count as usize];
    let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); mode_count as usize];

    let query_status = unsafe {
        QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut path_count,
            paths.as_mut_ptr(),
            &mut mode_count,
            modes.as_mut_ptr(),
            None,
        )
    };
    if query_status != ERROR_SUCCESS {
        return result;
    }

    for path in paths.iter().take(path_count as usize) {
        let mut src_name = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
            header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                size: std::mem::size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
                adapterId: path.sourceInfo.adapterId,
                id: path.sourceInfo.id,
            },
            ..Default::default()
        };
        let src_ok = unsafe { DisplayConfigGetDeviceInfo(&mut src_name.header) } == 0;
        if !src_ok {
            continue;
        }
        let gdi_name = utf16_slice_to_string(&src_name.viewGdiDeviceName);

        let mut white = DISPLAYCONFIG_SDR_WHITE_LEVEL {
            header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
                size: std::mem::size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32,
                adapterId: path.targetInfo.adapterId,
                id: path.targetInfo.id,
            },
            SDRWhiteLevel: 0,
        };
        let white_ok = unsafe { DisplayConfigGetDeviceInfo(&mut white.header) } == 0;
        if white_ok && white.SDRWhiteLevel > 0 {
            let nits = DisplayHdrInfo::sdr_white_from_raw(white.SDRWhiteLevel);
            result.insert(gdi_name, nits);
        }
    }

    result
}

#[cfg(windows)]
fn utf16_slice_to_string(slice: &[u16]) -> String {
    let len = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
    String::from_utf16_lossy(&slice[..len])
}

/// Locale-independent Windows PDH GPU Engine monitor.
/// CRITICAL INVARIANT: Uses `PdhAddEnglishCounterW` (NEVER `PdhAddCounterW`) so Russian/non-English Win11 works!
#[cfg(windows)]
struct PdhGpuMonitor {
    query: windows::Win32::System::Performance::PDH_HQUERY,
    counter: windows::Win32::System::Performance::PDH_HCOUNTER,
    primed: bool,
}

#[cfg(windows)]
impl PdhGpuMonitor {
    fn open() -> Option<Self> {
        use windows::Win32::System::Performance::{
            PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW, PdhOpenQueryW,
        };
        use windows::core::PCWSTR;

        let mut query = PDH_HQUERY::default();
        let status = unsafe { PdhOpenQueryW(PCWSTR::null(), 0, &mut query) };
        if status != 0 {
            warn!(status, "PdhOpenQueryW failed");
            return None;
        }

        let counter_path: Vec<u16> = r"\GPU Engine(*)\Utilization Percentage"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut counter = PDH_HCOUNTER::default();
        let add_status = unsafe {
            PdhAddEnglishCounterW(query, PCWSTR(counter_path.as_ptr()), 0, &mut counter)
        };
        if add_status != 0 {
            warn!(
                add_status,
                "PdhAddEnglishCounterW failed for GPU Engine wildcard"
            );
            unsafe {
                let _ = windows::Win32::System::Performance::PdhCloseQuery(query);
            }
            return None;
        }

        Some(Self {
            query,
            counter,
            primed: false,
        })
    }

    fn sample(&mut self) -> Vec<PdhEngineSample> {
        use windows::Win32::System::Performance::{
            PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PdhCollectQueryData,
            PdhGetFormattedCounterArrayW,
        };

        const PDH_MORE_DATA: u32 = 0x8000_07D2;

        let collect = unsafe { PdhCollectQueryData(self.query) };
        if collect != 0 {
            debug!(collect, "PdhCollectQueryData returned non-zero");
            return Vec::new();
        }
        if !self.primed {
            self.primed = true;
            return Vec::new();
        }

        let mut buf_size = 0u32;
        let mut item_count = 0u32;
        let first = unsafe {
            PdhGetFormattedCounterArrayW(
                self.counter,
                PDH_FMT_DOUBLE,
                &mut buf_size,
                &mut item_count,
                None,
            )
        };
        if first != PDH_MORE_DATA || buf_size == 0 {
            return Vec::new();
        }

        // Allocate aligned buffer for PDH_FMT_COUNTERVALUE_ITEM_W array
        let elem_size = std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>();
        let alloc_elems = (buf_size as usize).div_ceil(elem_size) + 1;
        let mut raw_buf: Vec<PDH_FMT_COUNTERVALUE_ITEM_W> =
            vec![PDH_FMT_COUNTERVALUE_ITEM_W::default(); alloc_elems];
        let mut actual_buf_size = (alloc_elems * elem_size) as u32;

        let second = unsafe {
            PdhGetFormattedCounterArrayW(
                self.counter,
                PDH_FMT_DOUBLE,
                &mut actual_buf_size,
                &mut item_count,
                Some(raw_buf.as_mut_ptr()),
            )
        };
        if second != 0 {
            debug!(second, "PdhGetFormattedCounterArrayW failed");
            return Vec::new();
        }

        let mut out = Vec::with_capacity(item_count as usize);
        for item in raw_buf.iter().take(item_count as usize) {
            if item.FmtValue.CStatus != 0 || item.szName.is_null() {
                continue;
            }
            let name = unsafe { item.szName.to_string() }.unwrap_or_default();
            let val = unsafe { item.FmtValue.Anonymous.doubleValue };
            if let Some(parsed) = parse_pdh_instance(&name, val) {
                out.push(parsed);
            }
        }
        out
    }
}

#[cfg(windows)]
impl Drop for PdhGpuMonitor {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::System::Performance::PdhCloseQuery(self.query);
        }
    }
}

/// Anti-cheat safe PID -> process name cache strictly using `CreateToolhelp32Snapshot`.
/// CRITICAL INVARIANT: ZERO `OpenProcess` calls on any PID (Vanguard / EAC / BattlEye / FACEIT safe).
#[cfg(windows)]
struct ProcessNameCache {
    map: HashMap<u32, String>,
    last_refresh: Instant,
}

#[cfg(windows)]
impl ProcessNameCache {
    fn new() -> Self {
        let mut cache = Self {
            map: HashMap::new(),
            last_refresh: Instant::now() - Duration::from_secs(10),
        };
        cache.refresh();
        cache
    }

    fn refresh_if_needed(&mut self, samples: &[PdhEngineSample]) {
        let stale = self.last_refresh.elapsed() >= Duration::from_secs(2);
        let unknown_heavy = samples
            .iter()
            .any(|s| s.utilization_pct > 5.0 && !self.map.contains_key(&s.pid));
        if stale || unknown_heavy {
            self.refresh();
        }
    }

    fn refresh(&mut self) {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
            TH32CS_SNAPPROCESS,
        };

        let Ok(snapshot) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }) else {
            return;
        };

        let mut next_map = HashMap::with_capacity(self.map.len().max(128));
        let mut entry = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };

        if unsafe { Process32FirstW(snapshot, &mut entry) }.is_ok() {
            loop {
                let exe_name = utf16_slice_to_string(&entry.szExeFile);
                next_map.insert(entry.th32ProcessID, exe_name);
                if unsafe { Process32NextW(snapshot, &mut entry) }.is_err() {
                    break;
                }
            }
        }

        unsafe {
            let _ = CloseHandle(snapshot);
        }
        self.map = next_map;
        self.last_refresh = Instant::now();
    }
}

#[cfg(windows)]
fn detect_foreground_layer_b_target(
    pid_names: &HashMap<u32, String>,
    active_vdec_pids: &[(u32, f64)],
) -> Option<(isize, String)> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::UI::WindowsAndMessaging::{
        GWL_STYLE, GetForegroundWindow, GetWindowLongW, GetWindowRect, GetWindowThreadProcessId,
        IsIconic, IsWindowVisible, WS_CAPTION,
    };

    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.is_invalid()
        || !unsafe { IsWindowVisible(hwnd) }.as_bool()
        || unsafe { IsIconic(hwnd) }.as_bool()
    {
        return None;
    }

    let mut pid = 0u32;
    unsafe {
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
    }
    if pid == 0 || pid == std::process::id() {
        return None;
    }

    let exe_name = pid_names.get(&pid)?.clone();
    // Never attach Layer B WGC to browsers (handled by Layer A WebGPU) or DWM
    if exe_name.eq_ignore_ascii_case("dwm.exe")
        || exe_name.eq_ignore_ascii_case("explorer.exe")
        || BROWSER_PROCESSES
            .iter()
            .any(|b| exe_name.eq_ignore_ascii_case(b))
    {
        return None;
    }

    let mut rect = RECT::default();
    if unsafe { GetWindowRect(hwnd, &mut rect) }.is_err() {
        return None;
    }
    let w = rect.right - rect.left;
    let h = rect.bottom - rect.top;
    if w < 360 || h < 240 {
        return None;
    }

    // Condition 1: Telegram Desktop borderless media viewer (handles CPU FFmpeg decoding too!)
    let style = unsafe { GetWindowLongW(hwnd, GWL_STYLE) } as u32;
    let has_caption = (style & WS_CAPTION.0) == WS_CAPTION.0;
    if is_telegram_media_viewer(&exe_name, has_caption, w, h) {
        return Some((hwnd.0 as isize, exe_name));
    }

    // Condition 2: Active hardware VCN VideoDecode on this process (VLC, PotPlayer, etc.)
    if active_vdec_pids.iter().any(|(vpid, _)| *vpid == pid) {
        return Some((hwnd.0 as isize, exe_name));
    }

    None
}

#[cfg(windows)]
fn query_quns_d3d_fullscreen() -> bool {
    use windows::Win32::UI::Shell::{QUNS_RUNNING_D3D_FULL_SCREEN, SHQueryUserNotificationState};

    matches!(
        unsafe { SHQueryUserNotificationState() },
        Ok(state) if state == QUNS_RUNNING_D3D_FULL_SCREEN
    )
}

#[cfg(windows)]
pub fn query_initial_display_hdr() -> DisplayHdrInfo {
    let mut monitor = DxgiDisplayMonitor::new();
    monitor.query_primary_display_hdr()
}

#[cfg(not(windows))]
pub fn query_initial_display_hdr() -> DisplayHdrInfo {
    DisplayHdrInfo::default()
}

/// Spawns the background Watchdog thread polling PDH English counters, Toolhelp32 process names,
/// QUNS fullscreen game state, and reacting to `WM_DISPLAYCHANGE` notifications.
#[cfg(windows)]
pub fn spawn_watchdog(
    events_tx: mpsc::UnboundedSender<OrchestratorEvent>,
    mut display_refresh_rx: mpsc::UnboundedReceiver<()>,
    active_webgpu_flag: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("radeon-vsr-watchdog".to_string())
        .spawn(move || {
            let mut pdh = PdhGpuMonitor::open();
            let mut proc_cache = ProcessNameCache::new();
            let mut dxgi = DxgiDisplayMonitor::new();
            let start = Instant::now();
            let empty_pids: HashSet<u32> = HashSet::new();

            info!(
                pdh_ready = pdh.is_some(),
                "Watchdog started (PdhAddEnglishCounterW + Toolhelp32 + QUNS + DXGI)"
            );

            while !stop_flag.load(Ordering::Relaxed) {
                // Drain any pending WM_DISPLAYCHANGE notifications (e.g. Win+Alt+B)
                let mut display_changed = false;
                while display_refresh_rx.try_recv().is_ok() {
                    display_changed = true;
                }
                if display_changed {
                    let hdr_info = dxgi.query_primary_display_hdr();
                    let _ = events_tx.send(OrchestratorEvent::DisplayUpdated(hdr_info));
                }

                let samples = pdh.as_mut().map(|p| p.sample()).unwrap_or_default();
                proc_cache.refresh_if_needed(&samples);

                let webgpu_active = active_webgpu_flag.load(Ordering::Relaxed);
                let gpu: GpuUtilizationSummary = aggregate_gpu_utilization(
                    &samples,
                    &proc_cache.map,
                    &empty_pids,
                    webgpu_active,
                );
                let quns = query_quns_d3d_fullscreen();
                let layer_b_target =
                    detect_foreground_layer_b_target(&proc_cache.map, &gpu.active_video_decode_pids);
                let now_ms = start.elapsed().as_millis() as u64;

                if events_tx
                    .send(OrchestratorEvent::WatchdogTick {
                        now_ms,
                        gpu,
                        quns_d3d_fullscreen: quns,
                        layer_b_target,
                    })
                    .is_err()
                {
                    break;
                }

                std::thread::sleep(Duration::from_millis(500));
            }
            info!("Watchdog stopped");
        })
        .expect("failed to spawn watchdog thread")
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn pdh_english_counter_opens_and_toolhelp_resolves_current_process() {
        let mut pdh = PdhGpuMonitor::open()
            .expect("PdhAddEnglishCounterW must succeed on Windows 11 regardless of locale");
        // Prime + collect
        let _ = pdh.sample();
        std::thread::sleep(Duration::from_millis(50));
        let _samples = pdh.sample();

        let cache = ProcessNameCache::new();
        let my_pid = std::process::id();
        let my_name = cache
            .map
            .get(&my_pid)
            .expect("CreateToolhelp32Snapshot must resolve our own PID without OpenProcess");
        assert!(
            my_name.to_ascii_lowercase().ends_with(".exe"),
            "unexpected process name: {my_name}"
        );
    }

    #[test]
    fn dxgi_and_displayconfig_query_returns_valid_sdr_white_and_luminance() {
        let info = query_initial_display_hdr();
        assert!(
            (80.0..=480.0).contains(&info.sdr_white_nits),
            "sdr_white_nits out of range: {}",
            info.sdr_white_nits
        );
        assert!(info.max_luminance_nits >= 80.0);
    }
}

