use crate::config::QualityMode;
use crate::gpu_profile::GpuProfile;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectiveQuality {
    Bypass,
    Enhance1x,
    Q1,
    Q2,
    Q3,
    Q4,
}

impl EffectiveQuality {
    pub fn step_down(self) -> Option<Self> {
        match self {
            Self::Q4 => Some(Self::Q3),
            Self::Q3 => Some(Self::Q2),
            Self::Q2 => Some(Self::Q1),
            Self::Q1 | Self::Enhance1x | Self::Bypass => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrayStatus {
    IdleGray,
    ActiveRed,
    GameYieldAmber,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub is_native_hdr: bool,
    pub is_sharp_4k: bool,
}

pub const FRAMETIME_BUDGET_MS: f64 = 13.5;
pub const OVER_BUDGET_WINDOWS_TO_STEP_DOWN: u32 = 3;
pub const GAME_YIELD_GPU_THRESHOLD_PCT: f64 = 25.0;
pub const GAME_YIELD_ENTER_MS: u64 = 1_500;
pub const GAME_YIELD_EXIT_MS: u64 = 4_500;

const EMA_ALPHA: f64 = 0.25;

#[derive(Debug, Clone, Default)]
pub struct QualityPolicyState {
    stream_resolution: Option<(u32, u32)>,
    locked_ceiling: Option<EffectiveQuality>,
    ema_frametime_ms: f64,
    consecutive_over_budget: u32,
}

impl QualityPolicyState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn select_quality(
        &mut self,
        enabled: bool,
        game_yield_active: bool,
        mode: QualityMode,
        stream: StreamMetadata,
    ) -> EffectiveQuality {
        self.select_quality_for_gpu(
            enabled,
            game_yield_active,
            mode,
            stream,
            &GpuProfile::default(),
        )
    }

    pub fn select_quality_for_gpu(
        &mut self,
        enabled: bool,
        game_yield_active: bool,
        mode: QualityMode,
        stream: StreamMetadata,
        gpu: &GpuProfile,
    ) -> EffectiveQuality {
        if !enabled || game_yield_active {
            return EffectiveQuality::Bypass;
        }

        let res_key = (stream.width, stream.height);
        if self.stream_resolution != Some(res_key) {
            self.stream_resolution = Some(res_key);
            self.reset_ceiling();
        }

        // Invariant: NEVER feed native/sharp 4K (>= 1800p) into a 2x model (would produce 8K!).
        if stream.is_sharp_4k || stream.height >= 1800 || stream.width >= 3200 {
            return EffectiveQuality::Enhance1x;
        }

        let base = match mode {
            QualityMode::Auto => gpu.auto_quality_for_stream(stream.width, stream.height, stream.fps),
            QualityMode::Q1 => EffectiveQuality::Q1,
            QualityMode::Q2 => EffectiveQuality::Q2,
            QualityMode::Q3 => EffectiveQuality::Q3,
            QualityMode::Q4 => EffectiveQuality::Q4,
        };

        if mode == QualityMode::Auto
            && let Some(ceiling) = self.locked_ceiling
        {
            return base.min(ceiling);
        }

        base
    }

    pub fn record_frametime_window(
        &mut self,
        current_quality: EffectiveQuality,
        window_avg_ms: f64,
    ) -> Option<EffectiveQuality> {
        if !window_avg_ms.is_finite() || window_avg_ms < 0.0 {
            return None;
        }

        if self.ema_frametime_ms <= 0.0 {
            self.ema_frametime_ms = window_avg_ms;
        } else {
            self.ema_frametime_ms =
                EMA_ALPHA * window_avg_ms + (1.0 - EMA_ALPHA) * self.ema_frametime_ms;
        }

        if self.ema_frametime_ms > FRAMETIME_BUDGET_MS {
            self.consecutive_over_budget += 1;
            if self.consecutive_over_budget >= OVER_BUDGET_WINDOWS_TO_STEP_DOWN {
                self.consecutive_over_budget = 0;
                if let Some(lower) = current_quality.step_down() {
                    self.locked_ceiling = Some(lower);
                    self.ema_frametime_ms = 0.0;
                    return Some(lower);
                }
            }
        } else {
            self.consecutive_over_budget = 0;
        }

        None
    }

    pub fn locked_ceiling(&self) -> Option<EffectiveQuality> {
        self.locked_ceiling
    }

    pub fn ema_frametime_ms(&self) -> f64 {
        self.ema_frametime_ms
    }

    pub fn reset_ceiling(&mut self) {
        self.locked_ceiling = None;
        self.ema_frametime_ms = 0.0;
        self.consecutive_over_budget = 0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameYieldTransition {
    Unchanged(bool),
    Entered,
    Exited,
}

#[derive(Debug, Clone, Default)]
pub struct GameYieldState {
    active: bool,
    high_since_ms: Option<u64>,
    idle_since_ms: Option<u64>,
}

impl GameYieldState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn update(
        &mut self,
        now_ms: u64,
        game_3d_compute_pct: f64,
        is_quns_d3d_fullscreen: bool,
    ) -> GameYieldTransition {
        if is_quns_d3d_fullscreen {
            self.idle_since_ms = None;
            self.high_since_ms = Some(now_ms);
            if !self.active {
                self.active = true;
                return GameYieldTransition::Entered;
            }
            return GameYieldTransition::Unchanged(true);
        }

        let is_high = game_3d_compute_pct.is_finite()
            && game_3d_compute_pct > GAME_YIELD_GPU_THRESHOLD_PCT;

        if is_high {
            self.idle_since_ms = None;
            if !self.active {
                let start = *self.high_since_ms.get_or_insert(now_ms);
                if now_ms.saturating_sub(start) >= GAME_YIELD_ENTER_MS {
                    self.active = true;
                    return GameYieldTransition::Entered;
                }
            }
            GameYieldTransition::Unchanged(self.active)
        } else {
            self.high_since_ms = None;
            if self.active {
                let start = *self.idle_since_ms.get_or_insert(now_ms);
                if now_ms.saturating_sub(start) >= GAME_YIELD_EXIT_MS {
                    self.active = false;
                    self.idle_since_ms = None;
                    return GameYieldTransition::Exited;
                }
            }
            GameYieldTransition::Unchanged(self.active)
        }
    }
}

pub fn compute_tray_status(
    enabled: bool,
    game_yield_active: bool,
    any_active_processing: bool,
) -> TrayStatus {
    if game_yield_active {
        TrayStatus::GameYieldAmber
    } else if enabled && any_active_processing {
        TrayStatus::ActiveRed
    } else {
        TrayStatus::IdleGray
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(w: u32, h: u32, fps: f32) -> StreamMetadata {
        StreamMetadata {
            width: w,
            height: h,
            fps,
            is_native_hdr: false,
            is_sharp_4k: false,
        }
    }

    #[test]
    fn auto_policy_selects_expected_tiers_by_resolution_and_fps() {
        let mut p = QualityPolicyState::new();

        // >= 1800p -> 1x HLSL (never 2x -> 8K)
        assert_eq!(
            p.select_quality(true, false, QualityMode::Auto, stream(3840, 2160, 60.0)),
            EffectiveQuality::Enhance1x
        );
        // <= 720p @ <= 30fps -> Q4
        assert_eq!(
            p.select_quality(true, false, QualityMode::Auto, stream(1280, 720, 24.0)),
            EffectiveQuality::Q4
        );
        // 1080p @ 60fps -> Q3
        assert_eq!(
            p.select_quality(true, false, QualityMode::Auto, stream(1920, 1080, 60.0)),
            EffectiveQuality::Q3
        );
        // 720p @ 60fps -> Q3
        assert_eq!(
            p.select_quality(true, false, QualityMode::Auto, stream(1280, 720, 60.0)),
            EffectiveQuality::Q3
        );
    }

    #[test]
    fn sharp_4k_wgc_never_runs_2x_even_with_manual_quality() {
        let mut p = QualityPolicyState::new();
        let sharp_4k = StreamMetadata {
            width: 3840,
            height: 2160,
            fps: 60.0,
            is_native_hdr: false,
            is_sharp_4k: true,
        };
        assert_eq!(
            p.select_quality(true, false, QualityMode::Q4, sharp_4k),
            EffectiveQuality::Enhance1x
        );
    }

    #[test]
    fn master_disabled_or_game_yield_forces_bypass() {
        let mut p = QualityPolicyState::new();
        assert_eq!(
            p.select_quality(false, false, QualityMode::Auto, stream(1920, 1080, 60.0)),
            EffectiveQuality::Bypass
        );
        assert_eq!(
            p.select_quality(true, true, QualityMode::Q4, stream(1920, 1080, 60.0)),
            EffectiveQuality::Bypass
        );
    }

    #[test]
    fn anti_oscillation_steps_down_after_three_windows_over_13_5ms_and_locks_until_abr() {
        let mut p = QualityPolicyState::new();
        let s720 = stream(1280, 720, 30.0);
        let q = p.select_quality(true, false, QualityMode::Auto, s720);
        assert_eq!(q, EffectiveQuality::Q4);

        // Two windows > 13.5ms -> still no step down
        assert_eq!(p.record_frametime_window(EffectiveQuality::Q4, 15.0), None);
        assert_eq!(p.record_frametime_window(EffectiveQuality::Q4, 15.0), None);
        // Third consecutive window > 13.5ms -> steps down Q4 -> Q3 and locks ceiling
        assert_eq!(
            p.record_frametime_window(EffectiveQuality::Q4, 15.0),
            Some(EffectiveQuality::Q3)
        );
        assert_eq!(p.locked_ceiling(), Some(EffectiveQuality::Q3));

        // Even after fast frames (6ms), ceiling stays locked at Q3 for same resolution (no oscillation!)
        assert_eq!(p.record_frametime_window(EffectiveQuality::Q3, 6.0), None);
        assert_eq!(
            p.select_quality(true, false, QualityMode::Auto, s720),
            EffectiveQuality::Q3
        );

        // ABR resolution change resets ceiling!
        let s480 = stream(854, 480, 30.0);
        assert_eq!(
            p.select_quality(true, false, QualityMode::Auto, s480),
            EffectiveQuality::Q4
        );
        assert_eq!(p.locked_ceiling(), None);
    }

    #[test]
    fn game_yield_hysteresis_1_5s_enter_and_4_5s_exit() {
        let mut gy = GameYieldState::new();

        // Spike for 1.0s then drop -> must NOT enter
        assert_eq!(gy.update(0, 40.0, false), GameYieldTransition::Unchanged(false));
        assert_eq!(gy.update(1000, 40.0, false), GameYieldTransition::Unchanged(false));
        assert_eq!(gy.update(1200, 10.0, false), GameYieldTransition::Unchanged(false));

        // Sustained >25% for 1.5s -> enters
        assert_eq!(gy.update(2000, 35.0, false), GameYieldTransition::Unchanged(false));
        assert_eq!(gy.update(3499, 35.0, false), GameYieldTransition::Unchanged(false));
        assert_eq!(gy.update(3500, 35.0, false), GameYieldTransition::Entered);
        assert!(gy.is_active());

        // Drop for 3.0s then spike again -> stays active (timer resets)
        assert_eq!(gy.update(4000, 5.0, false), GameYieldTransition::Unchanged(true));
        assert_eq!(gy.update(7000, 5.0, false), GameYieldTransition::Unchanged(true));
        assert_eq!(gy.update(7500, 30.0, false), GameYieldTransition::Unchanged(true));

        // Continuous idle for 4.5s -> exits
        assert_eq!(gy.update(8000, 5.0, false), GameYieldTransition::Unchanged(true));
        assert_eq!(gy.update(12499, 5.0, false), GameYieldTransition::Unchanged(true));
        assert_eq!(gy.update(12500, 5.0, false), GameYieldTransition::Exited);
        assert!(!gy.is_active());
    }

    #[test]
    fn quns_d3d_fullscreen_enters_game_yield_immediately() {
        let mut gy = GameYieldState::new();
        assert_eq!(gy.update(100, 0.0, true), GameYieldTransition::Entered);
        assert!(gy.is_active());
    }

    #[test]
    fn tray_status_colors_match_spec() {
        assert_eq!(compute_tray_status(true, true, true), TrayStatus::GameYieldAmber);
        assert_eq!(compute_tray_status(true, false, true), TrayStatus::ActiveRed);
        assert_eq!(compute_tray_status(true, false, false), TrayStatus::IdleGray);
        assert_eq!(compute_tray_status(false, false, true), TrayStatus::IdleGray);
    }
}
