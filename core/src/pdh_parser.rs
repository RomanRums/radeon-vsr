use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuEngineType {
    ThreeD,
    Compute,
    VideoDecode,
    VideoProcessing,
    Copy,
    Other(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct PdhEngineSample {
    pub pid: u32,
    pub engine_type: GpuEngineType,
    pub utilization_pct: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuUtilizationSummary {
    /// Total 3D + Compute utilization (%) from non-allowlisted processes (potential games).
    pub game_3d_compute_pct: f64,
    /// Process with highest non-allowlisted 3D/Compute load, if any.
    pub top_game_pid: Option<u32>,
    pub top_game_process: Option<String>,
    /// Active VideoDecode processes (pid, utilization_pct) sorted descending.
    pub active_video_decode_pids: Vec<(u32, f64)>,
}

/// Processes permanently excluded from Game Yield 3D/Compute accounting to prevent Self-DoS.
pub const ALWAYS_EXCLUDED_GAME_YIELD_PROCESSES: &[&str] = &[
    "dwm.exe",
    "radeon-vsr.exe",
    "mpv.exe",
    "vlc.exe",
    "mpc-hc64.exe",
    "mpc-hc.exe",
    "mpc-be64.exe",
    "mpc-be.exe",
    "potplayermini64.exe",
    "potplayermini.exe",
    "telegram.exe",
];

/// Browser processes excluded from Game Yield ONLY when WebGPU VSR session is active.
pub const BROWSER_PROCESSES: &[&str] = &["chrome.exe", "msedge.exe", "brave.exe"];

pub const VIDEO_DECODE_ACTIVE_THRESHOLD_PCT: f64 = 0.5;

pub fn parse_pdh_instance(instance_name: &str, value: f64) -> Option<PdhEngineSample> {
    let lower = instance_name.to_ascii_lowercase();
    let pid_start = lower.find("pid_")? + 4;
    let pid_rest = &lower[pid_start..];
    let pid_end = pid_rest.find('_').unwrap_or(pid_rest.len());
    let pid: u32 = pid_rest[..pid_end].parse().ok()?;

    let engtype_marker = "_engtype_";
    let eng_pos = lower.find(engtype_marker)? + engtype_marker.len();
    let raw_engtype = &instance_name[eng_pos..];
    let raw_lower = raw_engtype.to_ascii_lowercase();
    let normalized = strip_trailing_numeric_suffix(&raw_lower);

    let engine_type = match normalized {
        "3d" | "highpriority3d" => GpuEngineType::ThreeD,
        "compute" | "highprioritycompute" => GpuEngineType::Compute,
        "videodecode" => GpuEngineType::VideoDecode,
        "videoprocessing" => GpuEngineType::VideoProcessing,
        "copy" => GpuEngineType::Copy,
        _ => GpuEngineType::Other(raw_engtype.to_string()),
    };

    let utilization_pct = if value.is_finite() {
        value.clamp(0.0, 100.0)
    } else {
        0.0
    };

    Some(PdhEngineSample {
        pid,
        engine_type,
        utilization_pct,
    })
}

fn strip_trailing_numeric_suffix(s: &str) -> &str {
    if let Some((prefix, suffix)) = s.rsplit_once('_')
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
    {
        return prefix;
    }
    s
}

pub fn is_excluded_from_game_yield(
    process_name: Option<&str>,
    active_webgpu_session: bool,
    pid: u32,
    active_webgpu_pids: &HashSet<u32>,
) -> bool {
    if active_webgpu_pids.contains(&pid) {
        return true;
    }
    let Some(name) = process_name else {
        return false;
    };
    if ALWAYS_EXCLUDED_GAME_YIELD_PROCESSES
        .iter()
        .any(|ex| name.eq_ignore_ascii_case(ex))
    {
        return true;
    }
    if active_webgpu_session
        && BROWSER_PROCESSES
            .iter()
            .any(|b| name.eq_ignore_ascii_case(b))
    {
        return true;
    }
    false
}

pub fn aggregate_gpu_utilization(
    samples: &[PdhEngineSample],
    pid_names: &HashMap<u32, String>,
    active_webgpu_pids: &HashSet<u32>,
    active_webgpu_session: bool,
) -> GpuUtilizationSummary {
    let mut game_by_pid: HashMap<u32, f64> = HashMap::new();
    let mut vdec_by_pid: HashMap<u32, f64> = HashMap::new();

    for sample in samples {
        match sample.engine_type {
            GpuEngineType::ThreeD | GpuEngineType::Compute => {
                let proc_name = pid_names.get(&sample.pid).map(String::as_str);
                if !is_excluded_from_game_yield(
                    proc_name,
                    active_webgpu_session,
                    sample.pid,
                    active_webgpu_pids,
                ) {
                    *game_by_pid.entry(sample.pid).or_insert(0.0) += sample.utilization_pct;
                }
            }
            GpuEngineType::VideoDecode => {
                *vdec_by_pid.entry(sample.pid).or_insert(0.0) += sample.utilization_pct;
            }
            GpuEngineType::VideoProcessing | GpuEngineType::Copy | GpuEngineType::Other(_) => {}
        }
    }

    let total_game_pct: f64 = game_by_pid.values().sum::<f64>().min(100.0);
    let top_game = game_by_pid
        .into_iter()
        .filter(|(_, pct)| *pct > 0.0)
        .max_by(|a, b| a.1.total_cmp(&b.1));

    let (top_game_pid, top_game_process) = match top_game {
        Some((pid, _)) => (Some(pid), pid_names.get(&pid).cloned()),
        None => (None, None),
    };

    let mut active_video_decode_pids: Vec<(u32, f64)> = vdec_by_pid
        .into_iter()
        .filter(|(_, pct)| *pct > VIDEO_DECODE_ACTIVE_THRESHOLD_PCT)
        .map(|(pid, pct)| (pid, pct.min(100.0)))
        .collect();
    active_video_decode_pids.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    GpuUtilizationSummary {
        game_3d_compute_pct: total_game_pct,
        top_game_pid,
        top_game_process,
        active_video_decode_pids,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_windows_pdh_gpu_engine_instances() {
        let s1 = parse_pdh_instance(
            "pid_12345_luid_0x00000000_0x00012345_phys_0_eng_0_engtype_3D",
            42.5,
        )
        .unwrap();
        assert_eq!(s1.pid, 12345);
        assert_eq!(s1.engine_type, GpuEngineType::ThreeD);
        assert!((s1.utilization_pct - 42.5).abs() < 1e-6);

        let s2 = parse_pdh_instance(
            "pid_9988_luid_0x00000000_0x00012345_phys_0_eng_3_engtype_Compute_0",
            31.0,
        )
        .unwrap();
        assert_eq!(s2.pid, 9988);
        assert_eq!(s2.engine_type, GpuEngineType::Compute);

        let s3 = parse_pdh_instance(
            "pid_4444_luid_0x00000000_0x00012345_phys_0_eng_5_engtype_VideoDecode_1",
            18.2,
        )
        .unwrap();
        assert_eq!(s3.pid, 4444);
        assert_eq!(s3.engine_type, GpuEngineType::VideoDecode);

        let s4 = parse_pdh_instance(
            "pid_5555_luid_0x00000000_0x00012345_phys_0_eng_1_engtype_HighPriority3D",
            60.0,
        )
        .unwrap();
        assert_eq!(s4.engine_type, GpuEngineType::ThreeD);
    }

    #[test]
    fn handles_malformed_or_nan_pdh_instances() {
        assert!(parse_pdh_instance("_Total", 50.0).is_none());
        assert!(parse_pdh_instance("garbage_no_pid", 10.0).is_none());
        let clamped = parse_pdh_instance(
            "pid_100_luid_0x0_0x1_phys_0_eng_0_engtype_3D",
            f64::NAN,
        )
        .unwrap();
        assert_eq!(clamped.utilization_pct, 0.0);
    }

    #[test]
    fn prevents_self_dos_for_media_players_dwm_and_active_webgpu_browser() {
        let samples = vec![
            PdhEngineSample {
                pid: 100,
                engine_type: GpuEngineType::ThreeD,
                utilization_pct: 12.0,
            }, // dwm.exe
            PdhEngineSample {
                pid: 200,
                engine_type: GpuEngineType::Compute,
                utilization_pct: 38.0,
            }, // chrome.exe running ArtCNN WebGPU
            PdhEngineSample {
                pid: 300,
                engine_type: GpuEngineType::ThreeD,
                utilization_pct: 45.0,
            }, // mpv.exe
            PdhEngineSample {
                pid: 400,
                engine_type: GpuEngineType::Compute,
                utilization_pct: 30.0,
            }, // radeon-vsr.exe
            PdhEngineSample {
                pid: 200,
                engine_type: GpuEngineType::VideoDecode,
                utilization_pct: 14.0,
            },
        ];
        let mut names = HashMap::new();
        names.insert(100, "dwm.exe".to_string());
        names.insert(200, "Chrome.exe".to_string());
        names.insert(300, "mpv.exe".to_string());
        names.insert(400, "radeon-vsr.exe".to_string());

        let summary = aggregate_gpu_utilization(&samples, &names, &HashSet::new(), true);
        assert_eq!(summary.game_3d_compute_pct, 0.0);
        assert!(summary.top_game_pid.is_none());
        assert_eq!(summary.active_video_decode_pids, vec![(200, 14.0)]);
    }

    #[test]
    fn browser_3d_load_counts_when_no_webgpu_vsr_session_is_active() {
        let samples = vec![PdhEngineSample {
            pid: 200,
            engine_type: GpuEngineType::ThreeD,
            utilization_pct: 55.0,
        }];
        let mut names = HashMap::new();
        names.insert(200, "chrome.exe".to_string());

        let summary = aggregate_gpu_utilization(&samples, &names, &HashSet::new(), false);
        assert!((summary.game_3d_compute_pct - 55.0).abs() < 1e-6);
        assert_eq!(summary.top_game_pid, Some(200));
    }

    #[test]
    fn detects_real_game_across_3d_and_compute_engines() {
        let samples = vec![
            PdhEngineSample {
                pid: 9001,
                engine_type: GpuEngineType::ThreeD,
                utilization_pct: 20.0,
            },
            PdhEngineSample {
                pid: 9001,
                engine_type: GpuEngineType::Compute,
                utilization_pct: 18.0,
            },
            PdhEngineSample {
                pid: 500,
                engine_type: GpuEngineType::VideoDecode,
                utilization_pct: 22.0,
            },
        ];
        let mut names = HashMap::new();
        names.insert(9001, "Cyberpunk2077.exe".to_string());
        names.insert(500, "Telegram.exe".to_string());

        let summary = aggregate_gpu_utilization(&samples, &names, &HashSet::new(), true);
        assert!((summary.game_3d_compute_pct - 38.0).abs() < 1e-6);
        assert_eq!(summary.top_game_pid, Some(9001));
        assert_eq!(
            summary.top_game_process.as_deref(),
            Some("Cyberpunk2077.exe")
        );
        assert_eq!(summary.active_video_decode_pids, vec![(500, 22.0)]);
    }
}
