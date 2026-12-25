use crate::policy::EffectiveQuality;
use serde::{Deserialize, Serialize};

pub const AMD_PCI_VENDOR_ID: u32 = 0x1002;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RadeonGeneration {
    NonAmd,
    OtherAmd,
    Rdna2,
    Rdna3,
    Rdna4,
}

impl RadeonGeneration {
    pub fn arch_label(self) -> &'static str {
        match self {
            Self::Rdna4 => "RDNA 4",
            Self::Rdna3 => "RDNA 3",
            Self::Rdna2 => "RDNA 2",
            Self::OtherAmd => "AMD",
            Self::NonAmd => "GPU",
        }
    }

    pub fn series_label(self) -> &'static str {
        match self {
            Self::Rdna4 => "RX 9000",
            Self::Rdna3 => "RX 7000",
            Self::Rdna2 => "RX 6000",
            Self::OtherAmd => "Radeon",
            Self::NonAmd => "Generic",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuPerfTier {
    Entry,
    Mainstream,
    Performance,
    Flagship,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuProfile {
    pub adapter_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub vram_mb: u64,
    pub generation: RadeonGeneration,
    pub tier: GpuPerfTier,
    pub has_wmma: bool,
    pub low_vram_mode: bool,
    pub prefer_artcnn_directml_60fps: bool,
    pub supported_rx_series: bool,
}

impl Default for GpuProfile {
    fn default() -> Self {
        Self {
            adapter_name: "AMD Radeon GPU".to_string(),
            vendor_id: AMD_PCI_VENDOR_ID,
            device_id: 0,
            vram_mb: 16_384,
            generation: RadeonGeneration::Rdna4,
            tier: GpuPerfTier::Flagship,
            has_wmma: true,
            low_vram_mode: false,
            prefer_artcnn_directml_60fps: false,
            supported_rx_series: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterCandidate {
    pub index: u32,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_vram_bytes: u64,
    pub is_software: bool,
}

fn parse_rx_model(adapter_name: &str) -> Option<(u32, String)> {
    let lower = adapter_name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b'r' && bytes[i + 1] == b'x' {
            let mut j = i + 2;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'-') {
                j += 1;
            }
            let digit_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j - digit_start == 4
                && let Ok(num) = lower[digit_start..j].parse::<u32>()
            {
                let rest = lower[j..].trim_start();
                let mut suffix_parts = Vec::new();
                // Capture immediate attached letter like 'm' or 's' (e.g. 6700S, 7900M)
                if j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    let mut k = j;
                    while k < bytes.len() && bytes[k].is_ascii_alphanumeric() {
                        k += 1;
                    }
                    suffix_parts.push(lower[j..k].to_string());
                } else {
                    for tok in rest.split_whitespace().take(2) {
                        let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
                        if matches!(clean, "xt" | "xtx" | "gre" | "m" | "s" | "xl") {
                            suffix_parts.push(clean.to_string());
                        } else {
                            break;
                        }
                    }
                }
                return Some((num, suffix_parts.join(" ")));
            }
        }
        i += 1;
    }
    None
}

fn classify_by_amd_pci_id(device_id: u32, vram_mb: u64) -> Option<(RadeonGeneration, GpuPerfTier)> {
    match device_id {
        // RDNA 4 (RX 9000 Series): Navi 48 (RX 9070 / 9070 XT / 9070 GRE)
        0x7550 | 0x7551 => Some((RadeonGeneration::Rdna4, GpuPerfTier::Flagship)),
        // RDNA 4 (RX 9000 Series): Navi 44 (RX 9060 / 9060 XT)
        0x7590 | 0x7591 => {
            let tier = if vram_mb >= 12_000 {
                GpuPerfTier::Performance
            } else {
                GpuPerfTier::Mainstream
            };
            Some((RadeonGeneration::Rdna4, tier))
        }

        // RDNA 3 (RX 7000 Series): Navi 31 (RX 7900 XTX / XT / GRE / M)
        0x744C | 0x7448 | 0x745E => Some((RadeonGeneration::Rdna3, GpuPerfTier::Flagship)),
        // RDNA 3 (RX 7000 Series): Navi 32 (RX 7800 XT / 7700 XT)
        0x747E | 0x7470 | 0x7479 => Some((RadeonGeneration::Rdna3, GpuPerfTier::Performance)),
        // RDNA 3 (RX 7000 Series): Navi 33 (RX 7600 / 7600 XT / 7600M / 7700S)
        0x7480 | 0x7483 | 0x7489 => Some((RadeonGeneration::Rdna3, GpuPerfTier::Mainstream)),

        // RDNA 2 (RX 6000 Series): Navi 21 (RX 6950 XT / 6900 XT / 6800 XT / 6800)
        0x73BF | 0x73AF => Some((RadeonGeneration::Rdna2, GpuPerfTier::Performance)),
        // RDNA 2 (RX 6000 Series): Navi 22 (RX 6750 XT / 6750 GRE / 6700 XT / 6700 / 6850M / 6800M)
        0x73DF | 0x73DB => Some((RadeonGeneration::Rdna2, GpuPerfTier::Performance)),
        // RDNA 2 (RX 6000 Series): Navi 23 (RX 6650 XT / 6600 XT / 6600 / 6600M / 6700S)
        0x73FF | 0x73EF => Some((RadeonGeneration::Rdna2, GpuPerfTier::Mainstream)),
        // RDNA 2 (RX 6000 Series): Navi 24 (RX 6500 XT / 6400 / 6300 / 6500M)
        0x743F | 0x7422 | 0x7423 => Some((RadeonGeneration::Rdna2, GpuPerfTier::Entry)),

        _ => None,
    }
}

fn classify_by_rx_model(model: u32, suffix: &str, vram_mb: u64) -> Option<(RadeonGeneration, GpuPerfTier)> {
    let is_mobile_s_or_m = suffix.contains('m') || suffix.contains('s');
    match model {
        // RX 9000 Series (RDNA 4)
        9070..=9999 => Some((RadeonGeneration::Rdna4, GpuPerfTier::Flagship)),
        9060..=9069 => {
            let tier = if vram_mb >= 12_000 {
                GpuPerfTier::Performance
            } else {
                GpuPerfTier::Mainstream
            };
            Some((RadeonGeneration::Rdna4, tier))
        }
        9000..=9059 => Some((RadeonGeneration::Rdna4, GpuPerfTier::Mainstream)),

        // RX 7000 Series (RDNA 3)
        7900..=7999 => {
            let tier = if is_mobile_s_or_m {
                GpuPerfTier::Performance
            } else {
                GpuPerfTier::Flagship
            };
            Some((RadeonGeneration::Rdna3, tier))
        }
        7700..=7899 => {
            let tier = if is_mobile_s_or_m {
                GpuPerfTier::Mainstream
            } else {
                GpuPerfTier::Performance
            };
            Some((RadeonGeneration::Rdna3, tier))
        }
        7000..=7699 => Some((RadeonGeneration::Rdna3, GpuPerfTier::Mainstream)),

        // RX 6000 Series (RDNA 2)
        6700..=6999 => {
            let tier = if suffix.contains('s') {
                GpuPerfTier::Mainstream
            } else {
                GpuPerfTier::Performance
            };
            Some((RadeonGeneration::Rdna2, tier))
        }
        6600..=6699 => Some((RadeonGeneration::Rdna2, GpuPerfTier::Mainstream)),
        6000..=6599 => Some((RadeonGeneration::Rdna2, GpuPerfTier::Entry)),

        _ => None,
    }
}

impl GpuProfile {
    pub fn classify(
        adapter_name: &str,
        vendor_id: u32,
        device_id: u32,
        dedicated_vram_bytes: u64,
    ) -> Self {
        let vram_mb = dedicated_vram_bytes / (1024 * 1024);
        let rx_model = parse_rx_model(adapter_name);

        let (generation, tier) = if vendor_id == AMD_PCI_VENDOR_ID {
            if let Some((model, ref suffix)) = rx_model {
                classify_by_rx_model(model, suffix, vram_mb)
                    .or_else(|| classify_by_amd_pci_id(device_id, vram_mb))
                    .unwrap_or((RadeonGeneration::OtherAmd, GpuPerfTier::Entry))
            } else if let Some(by_id) = classify_by_amd_pci_id(device_id, vram_mb) {
                by_id
            } else {
                let fallback_tier = if vram_mb >= 8_000 {
                    GpuPerfTier::Mainstream
                } else {
                    GpuPerfTier::Entry
                };
                (RadeonGeneration::OtherAmd, fallback_tier)
            }
        } else {
            let fallback_tier = if vram_mb >= 16_000 {
                GpuPerfTier::Performance
            } else if vram_mb >= 8_000 {
                GpuPerfTier::Mainstream
            } else {
                GpuPerfTier::Entry
            };
            (RadeonGeneration::NonAmd, fallback_tier)
        };

        let has_wmma = matches!(generation, RadeonGeneration::Rdna3 | RadeonGeneration::Rdna4);
        let low_vram_mode = vram_mb > 0 && vram_mb <= 6_144;
        let prefer_artcnn_directml_60fps = tier <= GpuPerfTier::Mainstream;
        let supported_rx_series = matches!(
            generation,
            RadeonGeneration::Rdna2 | RadeonGeneration::Rdna3 | RadeonGeneration::Rdna4
        );

        Self {
            adapter_name: adapter_name.trim().to_string(),
            vendor_id,
            device_id,
            vram_mb,
            generation,
            tier,
            has_wmma,
            low_vram_mode,
            prefer_artcnn_directml_60fps,
            supported_rx_series,
        }
    }

    /// Selects the optimal `Auto` quality tier for the detected GPU generation, VRAM, and stream cadence.
    pub fn auto_quality_for_stream(&self, _width: u32, height: u32, fps: f32) -> EffectiveQuality {
        let is_low_res = height <= 720;
        let is_30fps = fps <= 31.0;

        match self.tier {
            GpuPerfTier::Flagship => {
                if is_low_res && is_30fps {
                    EffectiveQuality::Q4
                } else {
                    EffectiveQuality::Q3
                }
            }
            GpuPerfTier::Performance => {
                if is_low_res && is_30fps {
                    if self.has_wmma || self.vram_mb >= 12_000 {
                        EffectiveQuality::Q4
                    } else {
                        EffectiveQuality::Q3
                    }
                } else if is_low_res || is_30fps || self.has_wmma {
                    EffectiveQuality::Q3
                } else {
                    // RDNA 2 Performance (RX 6700-6950 XT) at 1080p60: smooth Q2 without WMMA
                    EffectiveQuality::Q2
                }
            }
            GpuPerfTier::Mainstream => {
                if is_low_res && is_30fps {
                    EffectiveQuality::Q3
                } else if is_low_res || is_30fps {
                    EffectiveQuality::Q2
                } else {
                    // RX 6600/XT, RX 7600/XT, RX 9060 8GB at 1080p60 -> fast ArtCNN Q1
                    EffectiveQuality::Q1
                }
            }
            GpuPerfTier::Entry => {
                if is_low_res && is_30fps {
                    EffectiveQuality::Q2
                } else {
                    // RX 6400 / RX 6500 XT 4GB -> fast ArtCNN Q1
                    EffectiveQuality::Q1
                }
            }
        }
    }

    /// Chooses the Layer B DirectML ONNX model ID respecting WMMA availability & 60fps budgets.
    pub fn preferred_directml_model(&self, quality: EffectiveQuality, fps: f32) -> &'static str {
        let high_fps = fps > 35.0;
        match quality {
            EffectiveQuality::Q4 => {
                if self.low_vram_mode && high_fps {
                    "ArtCNN_C4F32_DN"
                } else {
                    "2x-OpenProteus_Compact"
                }
            }
            EffectiveQuality::Q3 => {
                if self.prefer_artcnn_directml_60fps && high_fps {
                    "ArtCNN_C4F32_DN"
                } else {
                    "2x-NomosUni_span_multijpg"
                }
            }
            EffectiveQuality::Q2 => {
                if self.prefer_artcnn_directml_60fps && high_fps {
                    "ArtCNN_C4F32_DN"
                } else {
                    "2x-NomosUni_span_multijpg"
                }
            }
            EffectiveQuality::Q1 | EffectiveQuality::Enhance1x | EffectiveQuality::Bypass => {
                "ArtCNN_C4F32_DN"
            }
        }
    }

    /// Compact display badge for the Adrenalin Acrylic flyout (e.g. `RX 9070 • RDNA 4`).
    pub fn short_badge(&self) -> String {
        if let Some((model, suffix)) = parse_rx_model(&self.adapter_name) {
            let model_str = if suffix.is_empty() {
                format!("RX {model}")
            } else {
                format!("RX {model} {}", suffix.to_ascii_uppercase())
            };
            format!("{model_str} • {}", self.generation.arch_label())
        } else if !self.adapter_name.is_empty() {
            format!("{} • {}", self.adapter_name, self.generation.arch_label())
        } else {
            format!("{} • {}", self.generation.series_label(), self.generation.arch_label())
        }
    }
}

/// Scores and selects the best discrete AMD RX 6000/7000/9000 adapter over integrated GPUs & WARP.
pub fn pick_best_adapter_index(candidates: &[AdapterCandidate]) -> Option<u32> {
    candidates
        .iter()
        .filter(|c| !c.is_software)
        .max_by_key(|c| {
            let prof = GpuProfile::classify(&c.name, c.vendor_id, c.device_id, c.dedicated_vram_bytes);
            (
                prof.supported_rx_series,
                prof.generation,
                prof.tier,
                c.vendor_id == AMD_PCI_VENDOR_ID,
                c.dedicated_vram_bytes,
            )
        })
        .map(|c| c.index)
}

/// Lightweight DXGI-only GPU detection at daemon startup (creates ZERO D3D11/D3D12/DirectML devices!).
#[cfg(windows)]
pub fn detect_primary_gpu_profile() -> GpuProfile {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
    };

    let Ok(factory): Result<IDXGIFactory1, _> = (unsafe { CreateDXGIFactory1() }) else {
        return GpuProfile::default();
    };

    let mut candidates = Vec::new();
    let mut idx = 0u32;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(idx) } {
        if let Ok(desc) = unsafe { adapter.GetDesc1() } {
            let name_len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..name_len]);
            let is_software = (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
            candidates.push(AdapterCandidate {
                index: idx,
                name,
                vendor_id: desc.VendorId,
                device_id: desc.DeviceId,
                dedicated_vram_bytes: desc.DedicatedVideoMemory as u64,
                is_software,
            });
        }
        idx += 1;
    }

    if let Some(best_idx) = pick_best_adapter_index(&candidates)
        && let Some(best) = candidates.into_iter().find(|c| c.index == best_idx)
    {
        return GpuProfile::classify(
            &best.name,
            best.vendor_id,
            best.device_id,
            best.dedicated_vram_bytes,
        );
    }

    GpuProfile::default()
}

#[cfg(not(windows))]
pub fn detect_primary_gpu_profile() -> GpuProfile {
    GpuProfile::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn classifies_all_rx_9000_rdna4_cards_accurately() {
        let rx9070xt = GpuProfile::classify("AMD Radeon RX 9070 XT", 0x1002, 0x7550, 16 * GB);
        assert_eq!(rx9070xt.generation, RadeonGeneration::Rdna4);
        assert_eq!(rx9070xt.tier, GpuPerfTier::Flagship);
        assert!(rx9070xt.has_wmma);
        assert!(!rx9070xt.low_vram_mode);
        assert!(rx9070xt.supported_rx_series);
        assert_eq!(rx9070xt.short_badge(), "RX 9070 XT • RDNA 4");

        let rx9070 = GpuProfile::classify("AMD Radeon RX 9070", 0x1002, 0x7550, 16 * GB);
        assert_eq!(rx9070.generation, RadeonGeneration::Rdna4);
        assert_eq!(rx9070.tier, GpuPerfTier::Flagship);
        assert_eq!(rx9070.short_badge(), "RX 9070 • RDNA 4");

        let rx9060xt_16 = GpuProfile::classify("AMD Radeon RX 9060 XT", 0x1002, 0x7590, 16 * GB);
        assert_eq!(rx9060xt_16.generation, RadeonGeneration::Rdna4);
        assert_eq!(rx9060xt_16.tier, GpuPerfTier::Performance);
        assert!(rx9060xt_16.has_wmma);

        let rx9060xt_8 = GpuProfile::classify("AMD Radeon RX 9060 XT", 0x1002, 0x7590, 8 * GB);
        assert_eq!(rx9060xt_8.generation, RadeonGeneration::Rdna4);
        assert_eq!(rx9060xt_8.tier, GpuPerfTier::Mainstream);
    }

    #[test]
    fn classifies_all_rx_7000_rdna3_cards_accurately() {
        let rx7900xtx = GpuProfile::classify("AMD Radeon RX 7900 XTX", 0x1002, 0x744C, 24 * GB);
        assert_eq!(rx7900xtx.generation, RadeonGeneration::Rdna3);
        assert_eq!(rx7900xtx.tier, GpuPerfTier::Flagship);
        assert!(rx7900xtx.has_wmma);
        assert!(!rx7900xtx.prefer_artcnn_directml_60fps);
        assert_eq!(rx7900xtx.short_badge(), "RX 7900 XTX • RDNA 3");

        let rx7900gre = GpuProfile::classify("AMD Radeon RX 7900 GRE", 0x1002, 0x744C, 16 * GB);
        assert_eq!(rx7900gre.generation, RadeonGeneration::Rdna3);
        assert_eq!(rx7900gre.tier, GpuPerfTier::Flagship);

        let rx7800xt = GpuProfile::classify("AMD Radeon RX 7800 XT", 0x1002, 0x747E, 16 * GB);
        assert_eq!(rx7800xt.generation, RadeonGeneration::Rdna3);
        assert_eq!(rx7800xt.tier, GpuPerfTier::Performance);
        assert!(rx7800xt.has_wmma);

        let rx7700xt = GpuProfile::classify("AMD Radeon RX 7700 XT", 0x1002, 0x747E, 12 * GB);
        assert_eq!(rx7700xt.generation, RadeonGeneration::Rdna3);
        assert_eq!(rx7700xt.tier, GpuPerfTier::Performance);

        let rx7600 = GpuProfile::classify("AMD Radeon RX 7600", 0x1002, 0x7480, 8 * GB);
        assert_eq!(rx7600.generation, RadeonGeneration::Rdna3);
        assert_eq!(rx7600.tier, GpuPerfTier::Mainstream);
        assert!(rx7600.prefer_artcnn_directml_60fps);
        assert_eq!(rx7600.short_badge(), "RX 7600 • RDNA 3");
    }

    #[test]
    fn classifies_all_rx_6000_rdna2_cards_and_low_vram_tiers() {
        let rx6950xt = GpuProfile::classify("AMD Radeon RX 6950 XT", 0x1002, 0x73AF, 16 * GB);
        assert_eq!(rx6950xt.generation, RadeonGeneration::Rdna2);
        assert_eq!(rx6950xt.tier, GpuPerfTier::Performance);
        assert!(!rx6950xt.has_wmma);
        assert!(!rx6950xt.low_vram_mode);
        assert!(rx6950xt.supported_rx_series);
        assert_eq!(rx6950xt.short_badge(), "RX 6950 XT • RDNA 2");

        let rx6700xt = GpuProfile::classify("AMD Radeon RX 6700 XT", 0x1002, 0x73DF, 12 * GB);
        assert_eq!(rx6700xt.generation, RadeonGeneration::Rdna2);
        assert_eq!(rx6700xt.tier, GpuPerfTier::Performance);
        assert!(!rx6700xt.has_wmma);

        let rx6600 = GpuProfile::classify("AMD Radeon RX 6600", 0x1002, 0x73FF, 8 * GB);
        assert_eq!(rx6600.generation, RadeonGeneration::Rdna2);
        assert_eq!(rx6600.tier, GpuPerfTier::Mainstream);
        assert!(rx6600.prefer_artcnn_directml_60fps);

        let rx6500xt = GpuProfile::classify("AMD Radeon RX 6500 XT", 0x1002, 0x743F, 4 * GB);
        assert_eq!(rx6500xt.generation, RadeonGeneration::Rdna2);
        assert_eq!(rx6500xt.tier, GpuPerfTier::Entry);
        assert!(rx6500xt.low_vram_mode);
        assert!(rx6500xt.prefer_artcnn_directml_60fps);

        let rx6400 = GpuProfile::classify("AMD Radeon RX 6400", 0x1002, 0x743F, 4 * GB);
        assert_eq!(rx6400.generation, RadeonGeneration::Rdna2);
        assert_eq!(rx6400.tier, GpuPerfTier::Entry);
        assert!(rx6400.low_vram_mode);
    }

    #[test]
    fn pci_id_fallback_identifies_generations_when_name_is_generic() {
        let navi21 = GpuProfile::classify("AMD Engineering Sample", 0x1002, 0x73BF, 16 * GB);
        assert_eq!(navi21.generation, RadeonGeneration::Rdna2);
        assert_eq!(navi21.tier, GpuPerfTier::Performance);

        let navi31 = GpuProfile::classify("AMD Engineering Sample", 0x1002, 0x744C, 20 * GB);
        assert_eq!(navi31.generation, RadeonGeneration::Rdna3);
        assert_eq!(navi31.tier, GpuPerfTier::Flagship);

        let navi48 = GpuProfile::classify("AMD Engineering Sample", 0x1002, 0x7550, 16 * GB);
        assert_eq!(navi48.generation, RadeonGeneration::Rdna4);
        assert_eq!(navi48.tier, GpuPerfTier::Flagship);
    }

    #[test]
    fn auto_quality_scales_cleanly_across_rx_6000_7000_9000_tiers() {
        let rx9070 = GpuProfile::classify("AMD Radeon RX 9070", 0x1002, 0x7550, 16 * GB);
        assert_eq!(rx9070.auto_quality_for_stream(1280, 720, 30.0), EffectiveQuality::Q4);
        assert_eq!(rx9070.auto_quality_for_stream(1920, 1080, 60.0), EffectiveQuality::Q3);

        let rx7800xt = GpuProfile::classify("AMD Radeon RX 7800 XT", 0x1002, 0x747E, 16 * GB);
        assert_eq!(rx7800xt.auto_quality_for_stream(1280, 720, 30.0), EffectiveQuality::Q4);
        assert_eq!(rx7800xt.auto_quality_for_stream(1920, 1080, 60.0), EffectiveQuality::Q3);

        let rx6800xt = GpuProfile::classify("AMD Radeon RX 6800 XT", 0x1002, 0x73BF, 16 * GB);
        assert_eq!(rx6800xt.auto_quality_for_stream(1280, 720, 30.0), EffectiveQuality::Q4);
        assert_eq!(rx6800xt.auto_quality_for_stream(1920, 1080, 30.0), EffectiveQuality::Q3);
        assert_eq!(rx6800xt.auto_quality_for_stream(1920, 1080, 60.0), EffectiveQuality::Q2);

        let rx6600 = GpuProfile::classify("AMD Radeon RX 6600", 0x1002, 0x73FF, 8 * GB);
        assert_eq!(rx6600.auto_quality_for_stream(1280, 720, 30.0), EffectiveQuality::Q3);
        assert_eq!(rx6600.auto_quality_for_stream(1280, 720, 60.0), EffectiveQuality::Q2);
        assert_eq!(rx6600.auto_quality_for_stream(1920, 1080, 60.0), EffectiveQuality::Q1);

        let rx6400 = GpuProfile::classify("AMD Radeon RX 6400", 0x1002, 0x743F, 4 * GB);
        assert_eq!(rx6400.auto_quality_for_stream(1280, 720, 30.0), EffectiveQuality::Q2);
        assert_eq!(rx6400.auto_quality_for_stream(1920, 1080, 60.0), EffectiveQuality::Q1);
    }

    #[test]
    fn directml_model_routing_protects_non_wmma_and_low_vram_cards_at_60fps() {
        let rx9070 = GpuProfile::classify("AMD Radeon RX 9070", 0x1002, 0x7550, 16 * GB);
        assert_eq!(rx9070.preferred_directml_model(EffectiveQuality::Q4, 30.0), "2x-OpenProteus_Compact");
        assert_eq!(rx9070.preferred_directml_model(EffectiveQuality::Q3, 60.0), "2x-NomosUni_span_multijpg");
        assert_eq!(rx9070.preferred_directml_model(EffectiveQuality::Q1, 60.0), "ArtCNN_C4F32_DN");

        let rx6600 = GpuProfile::classify("AMD Radeon RX 6600", 0x1002, 0x73FF, 8 * GB);
        assert_eq!(rx6600.preferred_directml_model(EffectiveQuality::Q2, 60.0), "ArtCNN_C4F32_DN");
        assert_eq!(rx6600.preferred_directml_model(EffectiveQuality::Q3, 30.0), "2x-NomosUni_span_multijpg");
    }

    #[test]
    fn adapter_picker_prefers_discrete_rx_over_ryzen_igpu_and_software_warp() {
        let candidates = vec![
            AdapterCandidate {
                index: 0,
                name: "AMD Radeon(TM) Graphics".to_string(),
                vendor_id: 0x1002,
                device_id: 0x164E,
                dedicated_vram_bytes: 512 * 1024 * 1024,
                is_software: false,
            },
            AdapterCandidate {
                index: 1,
                name: "AMD Radeon RX 6700 XT".to_string(),
                vendor_id: 0x1002,
                device_id: 0x73DF,
                dedicated_vram_bytes: 12 * GB,
                is_software: false,
            },
            AdapterCandidate {
                index: 2,
                name: "Microsoft Basic Render Driver".to_string(),
                vendor_id: 0x1414,
                device_id: 0x008C,
                dedicated_vram_bytes: 0,
                is_software: true,
            },
        ];
        assert_eq!(pick_best_adapter_index(&candidates), Some(1));
    }

    #[cfg(windows)]
    #[test]
    fn live_dxgi_detects_local_amd_rx_gpu_without_creating_d3d12_device() {
        let prof = detect_primary_gpu_profile();
        assert!(!prof.adapter_name.is_empty());
        assert_eq!(prof.vendor_id, AMD_PCI_VENDOR_ID);
        assert!(prof.supported_rx_series);
    }
}
