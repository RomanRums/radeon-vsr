#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod native_host;
mod orchestrator;
mod overlay;
mod tray_flyout;
mod watchdog;

use crate::native_host::{
    DEFAULT_PIPE_NAME, ExtensionClientHub, is_launch_at_startup_enabled,
    is_native_messaging_invocation, register_native_messaging_host, run_bridge_mode,
    set_launch_at_startup,
};
use crate::orchestrator::{ClientId, Orchestrator, OrchestratorSink, TraySnapshot};
use crate::overlay::{OverlayCommand, OverlayController};
use crate::tray_flyout::TrayController;
use radeon_vsr_core::config::{Config, LoadOutcome, default_config_path, default_logs_dir};
use radeon_vsr_core::gpu_profile::detect_primary_gpu_profile;
use radeon_vsr_core::protocol::DaemonToExtension;
use std::fs::OpenOptions;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::mpsc;
use tracing::{info, warn};

struct LiveSink {
    hub: ExtensionClientHub,
    tray: TrayController,
    overlay: OverlayController,
}

impl OrchestratorSink for LiveSink {
    fn broadcast_extension(&mut self, msg: DaemonToExtension) {
        self.hub.broadcast(msg);
    }

    fn send_extension(&mut self, client_id: ClientId, msg: DaemonToExtension) {
        self.hub.send(client_id, msg);
    }

    fn send_overlay(&mut self, cmd: OverlayCommand) {
        self.overlay.send(cmd);
    }

    fn update_tray(&mut self, snapshot: TraySnapshot) {
        self.tray.update(snapshot);
    }

    fn on_game_yield_entered(&mut self) {
        info!("Game Yield VRAM trim triggered (Layer A suspended, Layer B Evict()+Trim())");
    }

    fn on_launch_at_startup_changed(&mut self, enabled: bool) {
        #[cfg(windows)]
        if let Ok(exe_path) = std::env::current_exe()
            && let Err(err) = set_launch_at_startup(enabled, &exe_path)
        {
            warn!(error = %err, enabled, "Failed to update Windows startup registry entry");
        }
    }
}

/// Initializes file-only logging in `%LOCALAPPDATA%\RadeonVSR\logs\`.
/// CRITICAL INVARIANT: NEVER logs to stdout (protects Chrome Native Messaging 4-byte framing).
fn init_file_logging(log_filename: &str) {
    let logs_dir = default_logs_dir();
    let _ = std::fs::create_dir_all(&logs_dir);
    let log_path = logs_dir.join(log_filename);

    if let Ok(file) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let _ = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(file))
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
            )
            .try_init();
    }
}

#[cfg(windows)]
struct SingleInstanceMutex(windows::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl Drop for SingleInstanceMutex {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

#[cfg(windows)]
fn acquire_single_instance_mutex() -> Option<SingleInstanceMutex> {
    use windows::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
    use windows::Win32::System::Threading::CreateMutexW;
    use windows::core::PCWSTR;

    let name: Vec<u16> = "Local\\RadeonVSR_SingleInstance_v1"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let handle = unsafe { CreateMutexW(None, false, PCWSTR(name.as_ptr())) }.ok()?;
    if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(handle);
        }
        return None;
    }
    Some(SingleInstanceMutex(handle))
}

#[cfg(windows)]
fn ensure_per_monitor_v2_dpi() {
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

#[cfg(windows)]
fn acquire_single_instance_mutex_with_retry() -> Option<SingleInstanceMutex> {
    let wait_restart = std::env::args().any(|a| a == "--wait-restart");
    let attempts = if wait_restart { 20 } else { 1 };
    for i in 0..attempts {
        if let Some(guard) = acquire_single_instance_mutex() {
            return Some(guard);
        }
        if i + 1 < attempts {
            std::thread::sleep(std::time::Duration::from_millis(150));
        }
    }
    None
}

fn main() {
    // LINE 1 INVARIANT: Dispatch Chrome/Edge/Brave Native Messaging bridge BEFORE any UI/GPU init!
    if is_native_messaging_invocation(std::env::args()) {
        init_file_logging("native-bridge.log");
        if let Err(err) = run_bridge_mode(DEFAULT_PIPE_NAME) {
            warn!(error = %err, "Native Messaging bridge exited with error");
        }
        return;
    }

    init_file_logging("radeon-vsr.log");

    // Optional CLI helper to register HKCU Native Messaging keys and exit cleanly
    if std::env::args().any(|a| a == "--register-native-host") {
        if let Ok(exe) = std::env::current_exe() {
            match register_native_messaging_host(&exe, &[]) {
                Ok(p) => info!(path = %p.display(), "Native Messaging host registered"),
                Err(err) => warn!(error = %err, "Native Messaging registration failed"),
            }
        }
        return;
    }

    #[cfg(windows)]
    {
        ensure_per_monitor_v2_dpi();

        let _instance_guard = match acquire_single_instance_mutex_with_retry() {
            Some(g) => g,
            None => {
                info!("Another instance of radeon-vsr.exe is already running; exiting");
                return;
            }
        };

        let config_path = default_config_path();
        let mut config = match Config::load_from_path(&config_path) {
            Ok(LoadOutcome::Loaded(c)) => c,
            Ok(LoadOutcome::CreatedDefault(c)) => {
                info!(path = %config_path.display(), "Created default config.toml");
                c
            }
            Ok(LoadOutcome::RecoveredFromCorrupt {
                config,
                backup_path,
            }) => {
                warn!(backup = %backup_path.display(), "Recovered corrupt config.toml to defaults");
                config
            }
            Err(err) => {
                warn!(error = %err, "Could not load config.toml; using in-memory defaults");
                Config::default()
            }
        };

        if let Ok(exe_path) = std::env::current_exe() {
            if let Err(err) = register_native_messaging_host(&exe_path, &[]) {
                warn!(error = %err, "Auto-registration of HKCU Native Messaging host failed");
            }
            // Keep config.launch_at_startup synchronized with HKCU Run key (and auto-heal moved exe path)
            let reg_startup = is_launch_at_startup_enabled();
            if config.launch_at_startup {
                let _ = set_launch_at_startup(true, &exe_path);
            } else if reg_startup {
                config.launch_at_startup = true;
            }
        }

        let initial_display = watchdog::query_initial_display_hdr();
        info!(?initial_display, "Initial display HDR/SDR metadata queried");

        let gpu_profile = detect_primary_gpu_profile();
        info!(
            adapter = %gpu_profile.adapter_name,
            generation = ?gpu_profile.generation,
            tier = ?gpu_profile.tier,
            vram_mb = gpu_profile.vram_mb,
            has_wmma = gpu_profile.has_wmma,
            low_vram_mode = gpu_profile.low_vram_mode,
            "Detected primary GPU profile (DXGI-only, 0 D3D12 init in idle)"
        );

        let mut orchestrator = Orchestrator::with_gpu(
            config.clone(),
            Some(config_path),
            initial_display.clone(),
            gpu_profile,
        );

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("failed to build Tokio runtime");

        let (events_tx, mut events_rx) = mpsc::unbounded_channel();
        let (display_refresh_tx, display_refresh_rx) = mpsc::unbounded_channel();
        let active_webgpu_flag = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let hub = ExtensionClientHub::new();

        let (overlay_controller, overlay_thread) =
            overlay::spawn_overlay_worker(config, initial_display, events_tx.clone());

        let (tray_controller, tray_thread) = tray_flyout::spawn_tray_thread(
            orchestrator.tray_snapshot(),
            events_tx.clone(),
            display_refresh_tx,
        );

        let watchdog_thread = watchdog::spawn_watchdog(
            events_tx.clone(),
            display_refresh_rx,
            active_webgpu_flag.clone(),
            stop_flag.clone(),
        );

        let mut sink = LiveSink {
            hub: hub.clone(),
            tray: tray_controller.clone(),
            overlay: overlay_controller.clone(),
        };

        let should_restart = rt.block_on(async move {
            let pipe_handle = match native_host::spawn_pipe_server(
                DEFAULT_PIPE_NAME.to_string(),
                hub,
                events_tx,
            ) {
                Ok(h) => Some(h),
                Err(err) => {
                    warn!(error = %err, "Failed to start Named Pipe server");
                    None
                }
            };

            info!("Radeon VSR daemon running (0 open TCP/UDP ports)");

            while let Some(event) = events_rx.recv().await {
                orchestrator.handle_event(event, &mut sink);
                active_webgpu_flag.store(
                    orchestrator.has_active_webgpu_session(),
                    Ordering::Relaxed,
                );
                if orchestrator.should_quit() {
                    break;
                }
            }

            if let Some(h) = pipe_handle {
                h.abort();
            }
            orchestrator.should_restart()
        });

        stop_flag.store(true, Ordering::Relaxed);
        overlay_controller.send(OverlayCommand::Shutdown);
        tray_controller.shutdown();
        let _ = watchdog_thread.join();
        let _ = overlay_thread.join();
        let _ = tray_thread.join();

        // Release SingleInstanceMutex BEFORE spawning the restarted instance!
        drop(_instance_guard);

        if should_restart {
            if let Ok(exe_path) = std::env::current_exe() {
                info!(exe = %exe_path.display(), "Spawning restarted Radeon VSR instance");
                let _ = std::process::Command::new(&exe_path)
                    .arg("--wait-restart")
                    .spawn();
            }
        } else {
            info!("Radeon VSR exited cleanly");
        }
    }
}
