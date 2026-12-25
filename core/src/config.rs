use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use thiserror::Error;
use tracing::warn;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QualityMode {
    #[default]
    Auto,
    Q1,
    Q2,
    Q3,
    Q4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkMode {
    #[default]
    AutoToast,
    Subtle,
    Off,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub enabled: bool,
    pub quality: QualityMode,
    pub video_hdr: bool,
    pub watermark: WatermarkMode,
    pub launch_at_startup: bool,
    pub split_screen_hotkey: String,
    pub wgc_excluded_processes: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: true,
            quality: QualityMode::Auto,
            video_hdr: true,
            watermark: WatermarkMode::AutoToast,
            launch_at_startup: false,
            split_screen_hotkey: "Alt+Shift+V".to_string(),
            wgc_excluded_processes: vec![
                "mpv.exe".to_string(),
                "mpc-hc64.exe".to_string(),
                "mpc-be64.exe".to_string(),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadOutcome {
    Loaded(Config),
    CreatedDefault(Config),
    RecoveredFromCorrupt {
        config: Config,
        backup_path: PathBuf,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotkeySpec {
    pub alt: bool,
    pub ctrl: bool,
    pub shift: bool,
    pub win: bool,
    pub vk_code: u32,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("TOML serialization error: {0}")]
    Serialize(#[from] toml::ser::Error),
    #[error("Invalid hotkey specification '{0}': {1}")]
    InvalidHotkey(String, &'static str),
}

impl Config {
    pub fn load_from_path(path: &Path) -> Result<LoadOutcome, ConfigError> {
        if !path.exists() {
            let cfg = Config::default();
            cfg.save_to_path(path)?;
            return Ok(LoadOutcome::CreatedDefault(cfg));
        }

        let raw = std::fs::read_to_string(path)?;
        match toml::from_str::<Config>(&raw) {
            Ok(cfg) => Ok(LoadOutcome::Loaded(cfg)),
            Err(parse_err) => {
                warn!(
                    path = %path.display(),
                    error = %parse_err,
                    "Corrupt config.toml detected; backing up and restoring defaults"
                );
                let backup_path = corrupt_backup_path(path);
                let _ = std::fs::copy(path, &backup_path);
                let cfg = Config::default();
                cfg.save_to_path(path)?;
                Ok(LoadOutcome::RecoveredFromCorrupt {
                    config: cfg,
                    backup_path,
                })
            }
        }
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), ConfigError> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;

        let serialized = toml::to_string_pretty(self)?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        tmp.write_all(serialized.as_bytes())?;
        tmp.as_file().sync_all()?;
        tmp.persist(path).map_err(|e| ConfigError::Io(e.error))?;
        Ok(())
    }

    pub fn is_wgc_excluded(&self, process_name: &str) -> bool {
        let needle = process_name.trim();
        self.wgc_excluded_processes
            .iter()
            .any(|p| p.trim().eq_ignore_ascii_case(needle))
    }
}

fn corrupt_backup_path(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".corrupt.bak");
    PathBuf::from(os)
}

pub fn parse_hotkey(spec: &str) -> Result<HotkeySpec, ConfigError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidHotkey(
            spec.to_string(),
            "hotkey string is empty",
        ));
    }

    let mut alt = false;
    let mut ctrl = false;
    let mut shift = false;
    let mut win = false;
    let mut vk_code: Option<u32> = None;

    for raw_part in trimmed.split('+') {
        let part = raw_part.trim();
        if part.is_empty() {
            return Err(ConfigError::InvalidHotkey(
                spec.to_string(),
                "empty token in hotkey combination",
            ));
        }
        match part.to_ascii_lowercase().as_str() {
            "alt" => alt = true,
            "ctrl" | "control" => ctrl = true,
            "shift" => shift = true,
            "win" | "super" | "meta" => win = true,
            key => {
                if vk_code.is_some() {
                    return Err(ConfigError::InvalidHotkey(
                        spec.to_string(),
                        "multiple primary keys specified",
                    ));
                }
                vk_code = Some(parse_vk_code(key).ok_or_else(|| {
                    ConfigError::InvalidHotkey(spec.to_string(), "unsupported key name")
                })?);
            }
        }
    }

    if !(alt || ctrl || shift || win) {
        return Err(ConfigError::InvalidHotkey(
            spec.to_string(),
            "at least one modifier (Alt, Ctrl, Shift, Win) is required",
        ));
    }

    let vk = vk_code.ok_or_else(|| {
        ConfigError::InvalidHotkey(spec.to_string(), "missing primary key")
    })?;

    Ok(HotkeySpec {
        alt,
        ctrl,
        shift,
        win,
        vk_code: vk,
    })
}

fn parse_vk_code(key: &str) -> Option<u32> {
    let upper = key.to_ascii_uppercase();
    if upper.len() == 1 {
        let b = upper.as_bytes()[0];
        if b.is_ascii_uppercase() || b.is_ascii_digit() {
            return Some(u32::from(b));
        }
    }
    if let Some(num_str) = upper.strip_prefix('F')
        && let Ok(n) = num_str.parse::<u32>()
        && (1..=12).contains(&n)
    {
        return Some(0x70 + (n - 1)); // VK_F1..VK_F12
    }
    None
}

/// Returns `%LOCALAPPDATA%\RadeonVSR` (never Program Files, per UIPI / asInvoker rules).
pub fn default_data_dir() -> PathBuf {
    if let Some(base) = directories::BaseDirs::new() {
        return base.data_local_dir().join("RadeonVSR");
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local).join("RadeonVSR");
    }
    PathBuf::from("RadeonVSR")
}

pub fn default_config_path() -> PathBuf {
    default_data_dir().join("config.toml")
}

pub fn default_logs_dir() -> PathBuf {
    default_data_dir().join("logs")
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn loads_and_creates_default_when_missing() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");

        let outcome = Config::load_from_path(&path).unwrap();
        assert_eq!(outcome, LoadOutcome::CreatedDefault(Config::default()));
        assert!(path.exists(), "default config should be written to disk");
    }

    #[test]
    fn atomic_save_and_roundtrip_preserves_all_fields() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("nested").join("config.toml");
        let cfg = Config {
            enabled: false,
            quality: QualityMode::Q3,
            video_hdr: false,
            watermark: WatermarkMode::Subtle,
            launch_at_startup: true,
            split_screen_hotkey: "Ctrl+Alt+S".to_string(),
            wgc_excluded_processes: vec!["mpv.exe".to_string(), "potplayermini64.exe".to_string()],
        };

        cfg.save_to_path(&path).unwrap();
        let outcome = Config::load_from_path(&path).unwrap();
        assert_eq!(outcome, LoadOutcome::Loaded(cfg));
    }

    #[test]
    fn corrupt_toml_creates_corrupt_bak_and_restores_defaults() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let bad_content = "enabled = [this is not valid toml";
        std::fs::write(&path, bad_content).unwrap();

        let outcome = Config::load_from_path(&path).unwrap();
        match outcome {
            LoadOutcome::RecoveredFromCorrupt {
                config,
                backup_path,
            } => {
                assert_eq!(config, Config::default());
                assert!(backup_path.to_string_lossy().ends_with(".corrupt.bak"));
                assert_eq!(std::fs::read_to_string(&backup_path).unwrap(), bad_content);
                assert_eq!(
                    Config::load_from_path(&path).unwrap(),
                    LoadOutcome::Loaded(Config::default())
                );
            }
            other => panic!("Expected RecoveredFromCorrupt, got {other:?}"),
        }
    }

    #[test]
    fn partial_toml_fills_missing_fields_with_defaults() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "video_hdr = false\nquality = \"q2\"\n").unwrap();

        let outcome = Config::load_from_path(&path).unwrap();
        let expected = Config {
            video_hdr: false,
            quality: QualityMode::Q2,
            ..Config::default()
        };
        assert_eq!(outcome, LoadOutcome::Loaded(expected));
    }

    #[test]
    fn wgc_exclusion_is_case_insensitive() {
        let cfg = Config::default();
        assert!(cfg.is_wgc_excluded("MPV.EXE"));
        assert!(cfg.is_wgc_excluded("mpc-hc64.exe"));
        assert!(!cfg.is_wgc_excluded("Telegram.exe"));
        assert!(!cfg.is_wgc_excluded("vlc.exe"));
    }

    #[test]
    fn parses_default_and_custom_hotkeys() {
        let def = parse_hotkey("Alt+Shift+V").unwrap();
        assert!(def.alt && def.shift && !def.ctrl && !def.win);
        assert_eq!(def.vk_code, b'V' as u32);

        let custom = parse_hotkey("ctrl + alt + f9").unwrap();
        assert!(custom.ctrl && custom.alt && !custom.shift && !custom.win);
        assert_eq!(custom.vk_code, 0x78); // VK_F9

        let digit = parse_hotkey("Win+5").unwrap();
        assert!(digit.win && !digit.alt);
        assert_eq!(digit.vk_code, b'5' as u32);
    }

    #[test]
    fn rejects_invalid_hotkeys() {
        assert!(parse_hotkey("").is_err());
        assert!(parse_hotkey("Alt+Shift").is_err());
        assert!(parse_hotkey("V").is_err());
        assert!(parse_hotkey("Alt+UnknownKey").is_err());
    }
}
