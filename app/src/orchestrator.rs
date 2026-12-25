use crate::overlay::{OverlayCommand, OverlayStatusReport};
use radeon_vsr_core::config::{Config, QualityMode, WatermarkMode};
use radeon_vsr_core::gpu_profile::GpuProfile;
use radeon_vsr_core::pdh_parser::GpuUtilizationSummary;
use radeon_vsr_core::policy::{
    EffectiveQuality, GameYieldState, GameYieldTransition, QualityPolicyState, StreamMetadata,
    TrayStatus, compute_tray_status,
};
use radeon_vsr_core::protocol::{DaemonToExtension, DisplayHdrInfo, ExtensionToDaemon};
use std::collections::HashMap;
use std::path::PathBuf;
use tracing::{info, warn};

pub type ClientId = u64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserAction {
    ToggleEnabled,
    SetQuality(QualityMode),
    ToggleVideoHdr,
    SetWatermark(WatermarkMode),
    ToggleSplitScreen,
    ToggleLaunchAtStartup,
    Restart,
    Quit,
}

#[derive(Debug, Clone)]
pub enum OrchestratorEvent {
    WatchdogTick {
        now_ms: u64,
        gpu: GpuUtilizationSummary,
        quns_d3d_fullscreen: bool,
        layer_b_target: Option<(isize, String)>,
    },
    OverlayStatus(OverlayStatusReport),
    DisplayUpdated(DisplayHdrInfo),
    ExtensionConnected {
        client_id: ClientId,
    },
    ExtensionDisconnected {
        client_id: ClientId,
    },
    ExtensionMessage {
        client_id: ClientId,
        msg: ExtensionToDaemon,
    },
    UserAction(UserAction),
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraySnapshot {
    pub status: TrayStatus,
    pub status_line: String,
    pub config: Config,
    pub display: DisplayHdrInfo,
    pub gpu: GpuProfile,
    pub split_screen: bool,
    pub game_yield_active: bool,
}

pub trait OrchestratorSink {
    fn broadcast_extension(&mut self, msg: DaemonToExtension);
    fn send_extension(&mut self, client_id: ClientId, msg: DaemonToExtension);
    fn send_overlay(&mut self, cmd: OverlayCommand);
    fn update_tray(&mut self, snapshot: TraySnapshot);
    fn on_game_yield_entered(&mut self);
    fn on_launch_at_startup_changed(&mut self, _enabled: bool) {}
}

#[derive(Debug, Clone)]
struct ClientSession {
    active: bool,
    processing: bool,
    stream: StreamMetadata,
    hdr_itm_active: bool,
    frametime_ms: f32,
    model_id: Option<String>,
    effective_quality: EffectiveQuality,
    window_accum_ms: f64,
    window_samples: u32,
}

impl Default for ClientSession {
    fn default() -> Self {
        Self {
            active: false,
            processing: false,
            stream: StreamMetadata {
                width: 1920,
                height: 1080,
                fps: 60.0,
                is_native_hdr: false,
                is_sharp_4k: false,
            },
            hdr_itm_active: false,
            frametime_ms: 0.0,
            model_id: None,
            effective_quality: EffectiveQuality::Bypass,
            window_accum_ms: 0.0,
            window_samples: 0,
        }
    }
}

pub struct Orchestrator {
    config: Config,
    config_path: Option<PathBuf>,
    display: DisplayHdrInfo,
    gpu: GpuProfile,
    policy: QualityPolicyState,
    game_yield: GameYieldState,
    game_process_name: Option<String>,
    split_screen: bool,
    clients: HashMap<ClientId, ClientSession>,
    overlay_status: Option<OverlayStatusReport>,
    attached_overlay_hwnd: Option<isize>,
    should_quit: bool,
    should_restart: bool,
}

impl Orchestrator {
    #[cfg(test)]
    pub fn new(config: Config, config_path: Option<PathBuf>, display: DisplayHdrInfo) -> Self {
        Self::with_gpu(config, config_path, display, GpuProfile::default())
    }

    pub fn with_gpu(
        config: Config,
        config_path: Option<PathBuf>,
        display: DisplayHdrInfo,
        gpu: GpuProfile,
    ) -> Self {
        Self {
            config,
            config_path,
            display,
            gpu,
            policy: QualityPolicyState::new(),
            game_yield: GameYieldState::new(),
            game_process_name: None,
            split_screen: false,
            clients: HashMap::new(),
            overlay_status: None,
            attached_overlay_hwnd: None,
            should_quit: false,
            should_restart: false,
        }
    }

    pub fn should_quit(&self) -> bool {
        self.should_quit
    }

    pub fn should_restart(&self) -> bool {
        self.should_restart
    }

    pub fn has_active_webgpu_session(&self) -> bool {
        !self.game_yield.is_active()
            && self.config.enabled
            && self.clients.values().any(|c| c.active && c.processing)
    }

    fn current_effective_quality(&mut self) -> EffectiveQuality {
        let primary_stream = self
            .clients
            .values()
            .find(|c| c.active)
            .map(|c| c.stream)
            .unwrap_or(StreamMetadata {
                width: 1920,
                height: 1080,
                fps: 60.0,
                is_native_hdr: false,
                is_sharp_4k: false,
            });
        self.policy.select_quality_for_gpu(
            self.config.enabled,
            self.game_yield.is_active(),
            self.config.quality,
            primary_stream,
            &self.gpu,
        )
    }

    fn build_state_sync(&mut self) -> DaemonToExtension {
        let effective_quality = self.current_effective_quality();
        let suspended = self.game_yield.is_active();
        let suspend_reason = if suspended {
            Some(
                self.game_process_name
                    .clone()
                    .unwrap_or_else(|| "GameActive".to_string()),
            )
        } else {
            None
        };
        DaemonToExtension::StateSync {
            enabled: self.config.enabled,
            quality: self.config.quality,
            effective_quality,
            video_hdr: self.config.video_hdr,
            watermark: self.config.watermark,
            suspended,
            suspend_reason,
            split_screen: self.split_screen,
            display: self.display.clone(),
            gpu: self.gpu.clone(),
        }
    }

    pub fn tray_snapshot(&self) -> TraySnapshot {
        let any_browser_processing = self.clients.values().any(|c| c.active && c.processing);
        let any_overlay_processing = self
            .overlay_status
            .as_ref()
            .is_some_and(|o| o.active && o.processing);
        let any_processing = any_browser_processing || any_overlay_processing;
        let status = compute_tray_status(
            self.config.enabled,
            self.game_yield.is_active(),
            any_processing,
        );

        let status_line = if self.game_yield.is_active() {
            let proc_label = self
                .game_process_name
                .as_deref()
                .unwrap_or("3D Application");
            format!("Game Yield ({proc_label}) • 0% GPU")
        } else if !self.config.enabled {
            "Disabled (Bypass)".to_string()
        } else if let Some(ov) = self
            .overlay_status
            .as_ref()
            .filter(|o| o.active && o.processing)
        {
            let q = match ov.effective_quality {
                EffectiveQuality::Enhance1x => "1x",
                EffectiveQuality::Q1 => "Q1",
                EffectiveQuality::Q2 => "Q2",
                EffectiveQuality::Q3 => "Q3",
                EffectiveQuality::Q4 => "Q4",
                EffectiveQuality::Bypass => "Bypass",
            };
            let app = ov.target_exe.as_deref().unwrap_or("Overlay");
            let model = ov.model_id.as_deref().unwrap_or("DirectML");
            let hdr_tag = if ov.hdr_itm_active { " • HDR" } else { "" };
            format!(
                "Active ({app} {}x{}) • {q} ({model}){hdr_tag} • {:.1} ms",
                ov.width, ov.height, ov.frametime_ms
            )
        } else if let Some(active) = self.clients.values().find(|c| c.active && c.processing) {
            let q = match active.effective_quality {
                EffectiveQuality::Enhance1x => "1x",
                EffectiveQuality::Q1 => "Q1",
                EffectiveQuality::Q2 => "Q2",
                EffectiveQuality::Q3 => "Q3",
                EffectiveQuality::Q4 => "Q4",
                EffectiveQuality::Bypass => "Bypass",
            };
            let model = active.model_id.as_deref().unwrap_or("ArtCNN");
            let hdr_tag = if active.hdr_itm_active { " • HDR" } else { "" };
            if active.frametime_ms > 0.0 {
                format!("Active • {q} ({model}){hdr_tag} • {:.1} ms", active.frametime_ms)
            } else {
                format!("Active • {q} ({model}){hdr_tag}")
            }
        } else if self.display.hdr_active {
            format!(
                "Idle • HDR Ready ({:.0} nit / {:.0} nit SDR)",
                self.display.max_luminance_nits, self.display.sdr_white_nits
            )
        } else {
            "Idle • SDR Display".to_string()
        };

        TraySnapshot {
            status,
            status_line,
            config: self.config.clone(),
            display: self.display.clone(),
            gpu: self.gpu.clone(),
            split_screen: self.split_screen,
            game_yield_active: self.game_yield.is_active(),
        }
    }

    fn persist_config(&self) {
        if let Some(path) = &self.config_path
            && let Err(err) = self.config.save_to_path(path)
        {
            warn!(path = %path.display(), error = %err, "Failed to persist config.toml");
        }
    }

    pub fn handle_event<S: OrchestratorSink>(
        &mut self,
        event: OrchestratorEvent,
        sink: &mut S,
    ) {
        match event {
            OrchestratorEvent::ExtensionConnected { client_id } => {
                info!(client_id, "Browser extension connected");
                self.clients.entry(client_id).or_default();
                let sync = self.build_state_sync();
                sink.send_extension(client_id, sync);
                sink.update_tray(self.tray_snapshot());
            }

            OrchestratorEvent::ExtensionDisconnected { client_id } => {
                info!(client_id, "Browser extension disconnected");
                self.clients.remove(&client_id);
                sink.update_tray(self.tray_snapshot());
            }

            OrchestratorEvent::ExtensionMessage { client_id, msg } => match msg {
                ExtensionToDaemon::Hello {
                    browser,
                    extension_version,
                    tab_id,
                } => {
                    info!(
                        client_id,
                        browser,
                        extension_version,
                        ?tab_id,
                        "Extension hello received"
                    );
                    self.clients.entry(client_id).or_default();
                    let sync = self.build_state_sync();
                    sink.send_extension(client_id, sync);
                }
                ExtensionToDaemon::Ping { timestamp_ms } => {
                    sink.send_extension(client_id, DaemonToExtension::Pong { timestamp_ms });
                }
                ExtensionToDaemon::VideoStatus {
                    active,
                    processing,
                    width,
                    height,
                    fps,
                    is_native_hdr,
                    is_drm,
                    effective_quality,
                    hdr_itm_active,
                    frametime_ms,
                    model_id,
                } => {
                    let prev_effective = self.current_effective_quality();
                    let entry = self.clients.entry(client_id).or_default();
                    let prev_processing = entry.processing;
                    let now_processing = processing && !is_native_hdr && !is_drm;
                    entry.active = active;
                    entry.processing = now_processing;
                    entry.stream = StreamMetadata {
                        width,
                        height,
                        fps,
                        is_native_hdr,
                        is_sharp_4k: width >= 3200 || height >= 1800,
                    };
                    entry.effective_quality = effective_quality;
                    entry.hdr_itm_active = hdr_itm_active;
                    entry.frametime_ms = frametime_ms;
                    entry.model_id = model_id;

                    // Feed frametime budget anti-oscillation policy (~500ms windows)
                    let mut stepped_down = false;
                    if entry.processing && frametime_ms > 0.0 && self.config.quality == QualityMode::Auto
                    {
                        entry.window_accum_ms += f64::from(frametime_ms);
                        entry.window_samples += 1;
                        if entry.window_samples >= 15 {
                            let avg = entry.window_accum_ms / f64::from(entry.window_samples);
                            entry.window_accum_ms = 0.0;
                            entry.window_samples = 0;
                            if let Some(lower) =
                                self.policy.record_frametime_window(effective_quality, avg)
                            {
                                info!(
                                    avg_ms = avg,
                                    ?lower,
                                    "Frametime exceeded 13.5 ms budget for 3 windows; locking lower quality ceiling"
                                );
                                stepped_down = true;
                            }
                        }
                    }

                    let next_effective = self.current_effective_quality();
                    if stepped_down || (active && next_effective != prev_effective) {
                        let sync = self.build_state_sync();
                        sink.broadcast_extension(sync);
                    }
                    if prev_processing != now_processing || stepped_down || active {
                        sink.update_tray(self.tray_snapshot());
                    }
                }
            },

            OrchestratorEvent::OverlayStatus(report) => {
                if !report.active {
                    self.attached_overlay_hwnd = None;
                }
                self.overlay_status = Some(report);
                sink.update_tray(self.tray_snapshot());
            }

            OrchestratorEvent::WatchdogTick {
                now_ms,
                gpu,
                quns_d3d_fullscreen,
                layer_b_target,
            } => {
                if gpu.top_game_process.is_some() {
                    self.game_process_name = gpu.top_game_process.clone();
                } else if quns_d3d_fullscreen && self.game_process_name.is_none() {
                    self.game_process_name = Some("Fullscreen 3D App".to_string());
                }

                match self.game_yield.update(
                    now_ms,
                    gpu.game_3d_compute_pct,
                    quns_d3d_fullscreen,
                ) {
                    GameYieldTransition::Entered => {
                        let reason = self
                            .game_process_name
                            .clone()
                            .unwrap_or_else(|| "GameActive".to_string());
                        info!(
                            reason,
                            gpu_pct = gpu.game_3d_compute_pct,
                            quns_d3d_fullscreen,
                            "Entering Game Yield"
                        );
                        self.attached_overlay_hwnd = None;
                        sink.on_game_yield_entered();
                        sink.send_overlay(OverlayCommand::SuspendAndTrim);
                        sink.broadcast_extension(DaemonToExtension::Suspend { reason });
                        let sync = self.build_state_sync();
                        sink.broadcast_extension(sync);
                        sink.update_tray(self.tray_snapshot());
                    }
                    GameYieldTransition::Exited => {
                        info!("Exiting Game Yield after 4.5s GPU idle");
                        self.game_process_name = None;
                        sink.broadcast_extension(DaemonToExtension::Resume);
                        let sync = self.build_state_sync();
                        sink.broadcast_extension(sync);
                        sink.update_tray(self.tray_snapshot());
                    }
                    GameYieldTransition::Unchanged(_) => {}
                }

                // Auto-attach Layer B Smart-WGC when an eligible non-excluded player is active
                if self.config.enabled && !self.game_yield.is_active()
                    && let Some((hwnd, exe_name)) = layer_b_target
                    && !self.config.is_wgc_excluded(&exe_name)
                    && self.attached_overlay_hwnd != Some(hwnd)
                {
                    self.attached_overlay_hwnd = Some(hwnd);
                    sink.send_overlay(OverlayCommand::AttachTarget { hwnd, exe_name });
                }
            }

            OrchestratorEvent::DisplayUpdated(hdr_info) => {
                if self.display != hdr_info {
                    info!(?hdr_info, "Display HDR/SDR white level updated");
                    self.display = hdr_info;
                    sink.send_overlay(OverlayCommand::UpdateState {
                        config: self.config.clone(),
                        display: self.display.clone(),
                        split_screen: self.split_screen,
                    });
                    let sync = self.build_state_sync();
                    sink.broadcast_extension(sync);
                    sink.update_tray(self.tray_snapshot());
                }
            }

            OrchestratorEvent::UserAction(action) => match action {
                UserAction::ToggleEnabled => {
                    self.config.enabled = !self.config.enabled;
                    if !self.config.enabled {
                        self.attached_overlay_hwnd = None;
                        sink.send_overlay(OverlayCommand::Detach);
                    }
                    self.persist_config();
                    sink.send_overlay(OverlayCommand::UpdateState {
                        config: self.config.clone(),
                        display: self.display.clone(),
                        split_screen: self.split_screen,
                    });
                    let sync = self.build_state_sync();
                    sink.broadcast_extension(sync);
                    sink.update_tray(self.tray_snapshot());
                }
                UserAction::SetQuality(q) => {
                    self.config.quality = q;
                    self.policy.reset_ceiling();
                    self.persist_config();
                    sink.send_overlay(OverlayCommand::UpdateState {
                        config: self.config.clone(),
                        display: self.display.clone(),
                        split_screen: self.split_screen,
                    });
                    let sync = self.build_state_sync();
                    sink.broadcast_extension(sync);
                    sink.update_tray(self.tray_snapshot());
                }
                UserAction::ToggleVideoHdr => {
                    self.config.video_hdr = !self.config.video_hdr;
                    self.persist_config();
                    sink.send_overlay(OverlayCommand::UpdateState {
                        config: self.config.clone(),
                        display: self.display.clone(),
                        split_screen: self.split_screen,
                    });
                    let sync = self.build_state_sync();
                    sink.broadcast_extension(sync);
                    sink.update_tray(self.tray_snapshot());
                }
                UserAction::SetWatermark(wm) => {
                    self.config.watermark = wm;
                    self.persist_config();
                    sink.send_overlay(OverlayCommand::UpdateState {
                        config: self.config.clone(),
                        display: self.display.clone(),
                        split_screen: self.split_screen,
                    });
                    let sync = self.build_state_sync();
                    sink.broadcast_extension(sync);
                    sink.update_tray(self.tray_snapshot());
                }
                UserAction::ToggleSplitScreen => {
                    self.split_screen = !self.split_screen;
                    sink.send_overlay(OverlayCommand::UpdateState {
                        config: self.config.clone(),
                        display: self.display.clone(),
                        split_screen: self.split_screen,
                    });
                    sink.broadcast_extension(DaemonToExtension::ToggleSplitScreen {
                        enabled: self.split_screen,
                    });
                    sink.update_tray(self.tray_snapshot());
                }
                UserAction::ToggleLaunchAtStartup => {
                    self.config.launch_at_startup = !self.config.launch_at_startup;
                    self.persist_config();
                    sink.on_launch_at_startup_changed(self.config.launch_at_startup);
                    sink.update_tray(self.tray_snapshot());
                }
                UserAction::Restart => {
                    info!("User requested clean restart");
                    sink.send_overlay(OverlayCommand::Shutdown);
                    self.should_restart = true;
                    self.should_quit = true;
                }
                UserAction::Quit => {
                    info!("User requested exit");
                    sink.send_overlay(OverlayCommand::Shutdown);
                    self.should_quit = true;
                }
            },
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[derive(Default)]
    struct MockSink {
        broadcasts: Vec<DaemonToExtension>,
        direct: Vec<(ClientId, DaemonToExtension)>,
        overlay_cmds: Vec<OverlayCommand>,
        tray_updates: Vec<TraySnapshot>,
        game_yield_evictions: usize,
    }

    impl OrchestratorSink for MockSink {
        fn broadcast_extension(&mut self, msg: DaemonToExtension) {
            self.broadcasts.push(msg);
        }
        fn send_extension(&mut self, client_id: ClientId, msg: DaemonToExtension) {
            self.direct.push((client_id, msg));
        }
        fn send_overlay(&mut self, cmd: OverlayCommand) {
            self.overlay_cmds.push(cmd);
        }
        fn update_tray(&mut self, snapshot: TraySnapshot) {
            self.tray_updates.push(snapshot);
        }
        fn on_game_yield_entered(&mut self) {
            self.game_yield_evictions += 1;
        }
    }

    fn hdr_display() -> DisplayHdrInfo {
        DisplayHdrInfo {
            hdr_active: true,
            max_luminance_nits: 1000.0,
            min_luminance_nits: 0.0,
            sdr_white_nits: 240.0,
        }
    }

    #[test]
    fn extension_connect_receives_initial_state_sync_with_hdr_info() {
        let mut orch = Orchestrator::new(Config::default(), None, hdr_display());
        let mut sink = MockSink::default();

        orch.handle_event(OrchestratorEvent::ExtensionConnected { client_id: 1 }, &mut sink);

        assert_eq!(sink.direct.len(), 1);
        assert_eq!(sink.direct[0].0, 1);
        match &sink.direct[0].1 {
            DaemonToExtension::StateSync {
                enabled,
                video_hdr,
                display,
                suspended,
                ..
            } => {
                assert!(*enabled);
                assert!(*video_hdr);
                assert!(!*suspended);
                assert_eq!(*display, hdr_display());
            }
            other => panic!("Expected StateSync, got {other:?}"),
        }
    }

    #[test]
    fn active_video_turns_tray_red_and_marks_webgpu_session_active() {
        let mut orch = Orchestrator::new(Config::default(), None, hdr_display());
        let mut sink = MockSink::default();

        orch.handle_event(OrchestratorEvent::ExtensionConnected { client_id: 7 }, &mut sink);
        orch.handle_event(
            OrchestratorEvent::ExtensionMessage {
                client_id: 7,
                msg: ExtensionToDaemon::VideoStatus {
                    active: true,
                    processing: true,
                    width: 1920,
                    height: 1080,
                    fps: 60.0,
                    is_native_hdr: false,
                    is_drm: false,
                    effective_quality: EffectiveQuality::Q3,
                    hdr_itm_active: true,
                    frametime_ms: 4.5,
                    model_id: Some("ArtCNN_C4F32_DN".to_string()),
                },
            },
            &mut sink,
        );

        assert!(orch.has_active_webgpu_session());
        let snap = orch.tray_snapshot();
        assert_eq!(snap.status, TrayStatus::ActiveRed);
        assert!(snap.status_line.contains("ArtCNN_C4F32_DN"));
        assert!(!sink.tray_updates.is_empty());
    }

    #[test]
    fn game_yield_suspends_extensions_turns_tray_amber_and_resumes_after_4_5s() {
        let mut orch = Orchestrator::new(Config::default(), None, hdr_display());
        let mut sink = MockSink::default();

        orch.handle_event(OrchestratorEvent::ExtensionConnected { client_id: 1 }, &mut sink);
        orch.handle_event(
            OrchestratorEvent::ExtensionMessage {
                client_id: 1,
                msg: ExtensionToDaemon::VideoStatus {
                    active: true,
                    processing: true,
                    width: 1280,
                    height: 720,
                    fps: 60.0,
                    is_native_hdr: false,
                    is_drm: false,
                    effective_quality: EffectiveQuality::Q3,
                    hdr_itm_active: true,
                    frametime_ms: 3.1,
                    model_id: Some("ArtCNN_C4F32_DN".to_string()),
                },
            },
            &mut sink,
        );

        let game_gpu = GpuUtilizationSummary {
            game_3d_compute_pct: 65.0,
            top_game_pid: Some(4242),
            top_game_process: Some("eldenring.exe".to_string()),
            active_video_decode_pids: vec![],
        };
        let idle_gpu = GpuUtilizationSummary {
            game_3d_compute_pct: 2.0,
            top_game_pid: None,
            top_game_process: None,
            active_video_decode_pids: vec![],
        };

        orch.handle_event(
            OrchestratorEvent::WatchdogTick {
                now_ms: 1000,
                gpu: game_gpu.clone(),
                quns_d3d_fullscreen: false,
                layer_b_target: None,
            },
            &mut sink,
        );
        orch.handle_event(
            OrchestratorEvent::WatchdogTick {
                now_ms: 2600,
                gpu: game_gpu,
                quns_d3d_fullscreen: false,
                layer_b_target: None,
            },
            &mut sink,
        );

        assert_eq!(orch.tray_snapshot().status, TrayStatus::GameYieldAmber);
        assert_eq!(sink.game_yield_evictions, 1);
        assert!(sink
            .overlay_cmds
            .iter()
            .any(|c| matches!(c, OverlayCommand::SuspendAndTrim)));
        assert!(sink
            .broadcasts
            .iter()
            .any(|m| matches!(m, DaemonToExtension::Suspend { .. })));

        sink.broadcasts.clear();
        orch.handle_event(
            OrchestratorEvent::WatchdogTick {
                now_ms: 3000,
                gpu: idle_gpu.clone(),
                quns_d3d_fullscreen: false,
                layer_b_target: None,
            },
            &mut sink,
        );
        orch.handle_event(
            OrchestratorEvent::WatchdogTick {
                now_ms: 7600,
                gpu: idle_gpu,
                quns_d3d_fullscreen: false,
                layer_b_target: None,
            },
            &mut sink,
        );

        assert_eq!(orch.tray_snapshot().status, TrayStatus::ActiveRed);
        assert!(sink
            .broadcasts
            .iter()
            .any(|m| matches!(m, DaemonToExtension::Resume)));
    }

    #[test]
    fn user_tray_actions_persist_config_and_broadcast_state() {
        let dir = tempdir().unwrap();
        let cfg_path = dir.path().join("config.toml");
        let mut orch = Orchestrator::new(Config::default(), Some(cfg_path.clone()), hdr_display());
        let mut sink = MockSink::default();

        orch.handle_event(
            OrchestratorEvent::UserAction(UserAction::SetQuality(QualityMode::Q2)),
            &mut sink,
        );
        orch.handle_event(
            OrchestratorEvent::UserAction(UserAction::ToggleSplitScreen),
            &mut sink,
        );

        let loaded = Config::load_from_path(&cfg_path).unwrap();
        match loaded {
            radeon_vsr_core::config::LoadOutcome::Loaded(c) => {
                assert_eq!(c.quality, QualityMode::Q2);
            }
            other => panic!("Expected saved config, got {other:?}"),
        }
        assert!(sink
            .broadcasts
            .iter()
            .any(|m| matches!(m, DaemonToExtension::ToggleSplitScreen { enabled: true })));
    }

    #[test]
    fn display_change_updates_hdr_info_and_broadcasts_to_extensions() {
        let mut orch = Orchestrator::new(Config::default(), None, DisplayHdrInfo::default());
        let mut sink = MockSink::default();

        let new_hdr = hdr_display();
        orch.handle_event(OrchestratorEvent::DisplayUpdated(new_hdr.clone()), &mut sink);

        assert_eq!(orch.tray_snapshot().display, new_hdr);
        assert!(sink.broadcasts.iter().any(|m| matches!(
            m,
            DaemonToExtension::StateSync { display, .. } if *display == new_hdr
        )));
    }

    #[test]
    fn startup_toggle_and_restart_actions_work_cleanly() {
        let dir = tempdir().unwrap();
        let cfg_path = dir.path().join("config.toml");
        let mut orch = Orchestrator::new(Config::default(), Some(cfg_path.clone()), hdr_display());
        let mut sink = MockSink::default();

        assert!(!orch.tray_snapshot().config.launch_at_startup);
        orch.handle_event(
            OrchestratorEvent::UserAction(UserAction::ToggleLaunchAtStartup),
            &mut sink,
        );
        assert!(orch.tray_snapshot().config.launch_at_startup);

        let loaded = Config::load_from_path(&cfg_path).unwrap();
        match loaded {
            radeon_vsr_core::config::LoadOutcome::Loaded(c) => assert!(c.launch_at_startup),
            other => panic!("Expected saved config, got {other:?}"),
        }

        assert!(!orch.should_restart());
        assert!(!orch.should_quit());
        orch.handle_event(OrchestratorEvent::UserAction(UserAction::Restart), &mut sink);
        assert!(orch.should_restart());
        assert!(orch.should_quit());
    }
}
