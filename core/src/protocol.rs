use crate::config::{QualityMode, WatermarkMode};
use crate::gpu_profile::GpuProfile;
use crate::policy::EffectiveQuality;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{ErrorKind, Read, Write};
use thiserror::Error;

/// Chrome Native Messaging enforces a 1 MiB message limit from host to extension.
pub const MAX_NATIVE_MESSAGE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayHdrInfo {
    pub hdr_active: bool,
    pub max_luminance_nits: f32,
    pub min_luminance_nits: f32,
    pub sdr_white_nits: f32,
}

impl Default for DisplayHdrInfo {
    fn default() -> Self {
        Self {
            hdr_active: false,
            max_luminance_nits: 200.0,
            min_luminance_nits: 0.0,
            sdr_white_nits: 200.0,
        }
    }
}

impl DisplayHdrInfo {
    /// Converts Windows `DISPLAYCONFIG_SDR_WHITE_LEVEL.SDRWhiteLevel` raw units into nits.
    /// Per Microsoft Docs: `nits = (SDRWhiteLevel / 1000.0) * 80.0`, clamped safely to `[80.0, 480.0]`.
    pub fn sdr_white_from_raw(raw_level: u32) -> f32 {
        let nits = (raw_level as f32) * 80.0 / 1000.0;
        nits.clamp(80.0, 480.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonToExtension {
    StateSync {
        enabled: bool,
        quality: QualityMode,
        effective_quality: EffectiveQuality,
        video_hdr: bool,
        watermark: WatermarkMode,
        suspended: bool,
        suspend_reason: Option<String>,
        split_screen: bool,
        display: DisplayHdrInfo,
        #[serde(default)]
        gpu: GpuProfile,
    },
    Suspend {
        reason: String,
    },
    Resume,
    ToggleSplitScreen {
        enabled: bool,
    },
    Pong {
        timestamp_ms: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExtensionToDaemon {
    Hello {
        browser: String,
        extension_version: String,
        tab_id: Option<u32>,
    },
    VideoStatus {
        active: bool,
        processing: bool,
        width: u32,
        height: u32,
        fps: f32,
        is_native_hdr: bool,
        is_drm: bool,
        effective_quality: EffectiveQuality,
        hdr_itm_active: bool,
        frametime_ms: f32,
        model_id: Option<String>,
    },
    Ping {
        timestamp_ms: u64,
    },
}

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Message size {0} exceeds maximum {MAX_NATIVE_MESSAGE_BYTES} bytes")]
    MessageTooLarge(usize),
    #[error("End of stream")]
    Eof,
}

pub fn write_native_frame<W: Write, T: Serialize>(
    writer: &mut W,
    msg: &T,
) -> Result<(), ProtocolError> {
    let payload = serde_json::to_vec(msg)?;
    if payload.len() > MAX_NATIVE_MESSAGE_BYTES {
        return Err(ProtocolError::MessageTooLarge(payload.len()));
    }
    let len_bytes = (payload.len() as u32).to_le_bytes();
    writer.write_all(&len_bytes)?;
    writer.write_all(&payload)?;
    writer.flush()?;
    Ok(())
}

pub fn read_native_frame<R: Read, T: for<'de> Deserialize<'de>>(
    reader: &mut R,
) -> Result<T, ProtocolError> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(err) if err.kind() == ErrorKind::UnexpectedEof => return Err(ProtocolError::Eof),
        Err(err) => return Err(ProtocolError::Io(err)),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_NATIVE_MESSAGE_BYTES {
        return Err(ProtocolError::MessageTooLarge(len));
    }
    let mut payload = vec![0u8; len];
    match reader.read_exact(&mut payload) {
        Ok(()) => {}
        Err(err) if err.kind() == ErrorKind::UnexpectedEof => return Err(ProtocolError::Eof),
        Err(err) => return Err(ProtocolError::Io(err)),
    }
    Ok(serde_json::from_slice(&payload)?)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

pub fn verify_sha256_hex(bytes: &[u8], expected_hex: &str) -> bool {
    sha256_hex(bytes).eq_ignore_ascii_case(expected_hex.trim())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn converts_windows_sdr_white_level_accurately() {
        // 1000 => 80 nits (0% slider)
        assert!((DisplayHdrInfo::sdr_white_from_raw(1000) - 80.0).abs() < 1e-4);
        // 3000 => 240 nits (40% slider on Win11)
        assert!((DisplayHdrInfo::sdr_white_from_raw(3000) - 240.0).abs() < 1e-4);
        // 6000 => 480 nits (100% slider)
        assert!((DisplayHdrInfo::sdr_white_from_raw(6000) - 480.0).abs() < 1e-4);
        // Zero/uninitialized clamps to safe minimum 80.0
        assert!((DisplayHdrInfo::sdr_white_from_raw(0) - 80.0).abs() < 1e-4);
    }

    #[test]
    fn native_framing_roundtrips_state_sync_with_hdr_metadata() {
        let msg = DaemonToExtension::StateSync {
            enabled: true,
            quality: QualityMode::Auto,
            effective_quality: EffectiveQuality::Q3,
            video_hdr: true,
            watermark: WatermarkMode::AutoToast,
            suspended: false,
            suspend_reason: None,
            split_screen: false,
            display: DisplayHdrInfo {
                hdr_active: true,
                max_luminance_nits: 1000.0,
                min_luminance_nits: 0.0,
                sdr_white_nits: 240.0,
            },
            gpu: GpuProfile::default(),
        };

        let mut buf = Vec::new();
        write_native_frame(&mut buf, &msg).unwrap();

        let len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        assert_eq!(len, buf.len() - 4);

        let mut cursor = Cursor::new(buf);
        let decoded: DaemonToExtension = read_native_frame(&mut cursor).unwrap();
        assert_eq!(decoded, msg);
    }

    #[test]
    fn native_framing_roundtrips_extension_video_status() {
        let msg = ExtensionToDaemon::VideoStatus {
            active: true,
            processing: true,
            width: 1920,
            height: 1080,
            fps: 60.0,
            is_native_hdr: false,
            is_drm: false,
            effective_quality: EffectiveQuality::Q3,
            hdr_itm_active: true,
            frametime_ms: 4.2,
            model_id: Some("ArtCNN_C4F32_DN".to_string()),
        };

        let mut buf = Vec::new();
        write_native_frame(&mut buf, &msg).unwrap();
        let mut cursor = Cursor::new(buf);
        let decoded: ExtensionToDaemon = read_native_frame(&mut cursor).unwrap();
        assert_eq!(decoded, msg);
    }

    #[test]
    fn rejects_oversized_native_frame() {
        let huge_len = ((MAX_NATIVE_MESSAGE_BYTES + 1) as u32).to_le_bytes();
        let mut cursor = Cursor::new(huge_len.to_vec());
        let res: Result<ExtensionToDaemon, _> = read_native_frame(&mut cursor);
        assert!(matches!(res, Err(ProtocolError::MessageTooLarge(_))));
    }

    #[test]
    fn verifies_sha256_case_insensitively() {
        let wrong = "7162be8eb7ef54eb74c158a4fd2bf0326a7445175f181f29a2eb1f38c28489c3";
        assert!(verify_sha256_hex(
            b"hello",
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        ));
        assert!(verify_sha256_hex(
            b"hello",
            "2CF24DBA5FB0A30E26E83B2AC5B9E29E1B161E5C1FA7425E73043362938B9824"
        ));
        assert!(!verify_sha256_hex(b"hello", wrong));
    }
}
