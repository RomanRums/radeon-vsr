pub mod dml_backend;
pub mod hdr_itm;

use thiserror::Error;

pub const TILE_SIZE: u32 = 512;
pub const TILE_OVERLAP: u32 = 16;
pub const TILE_STRIDE: u32 = TILE_SIZE - 2 * TILE_OVERLAP; // 480 px interior per tile
pub const NATIVE_HDR_PIXEL_RATIO_THRESHOLD: f32 = 0.01; // > 1% pixels above 1.10 scRGB -> native HDR bypass
pub const SHARP_4K_HF_RATIO_THRESHOLD: f32 = 0.24;
pub const AUTO_CROP_SHRINK_DELAY_MS: u64 = 5_000;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("Win32/DXGI/D3D error: {0}")]
    Win32(String),
    #[error("DirectML / ONNX Runtime error: {0}")]
    DirectMl(String),
    #[error("Model SHA-256 verification failed for {0}")]
    ModelHashMismatch(String),
    #[error("GPU device removed / TDR reset ({0})")]
    DeviceRemoved(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileSpec {
    /// Top-left origin in logical processing coordinates (may be negative on outer borders).
    pub src_origin_x: i32,
    pub src_origin_y: i32,
    /// Destination top-left in 2x upscaled output canvas.
    pub dst_x: u32,
    pub dst_y: u32,
    /// Valid interior width/height copied from the 1024x1024 output tile.
    pub interior_w: u32,
    pub interior_h: u32,
    /// Offset inside the 1024x1024 tile (0 on outer frame edges, 32 on interior overlap seams).
    pub tile_src_off_x: u32,
    pub tile_src_off_y: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgcScalingPath {
    /// Native sharp 4K (>= 1800p with high optical HF energy) -> 1x HLSL (< 1.5 ms), never 2x!
    Enhance1x,
    /// Soft 4K WGC window (upscaled 480p-1080p in Telegram/VLC) -> clean downscale to 1080p -> 2x DirectML -> 4K.
    DownscaleTo1080Then2x { proc_w: u32, proc_h: u32 },
    /// Standard <= 1440p input -> direct 2x DirectML.
    Direct2x { proc_w: u32, proc_h: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameAnalysis {
    pub is_native_hdr: bool,
    pub hdr_pixel_ratio: f32,
    pub hf_ratio: f32,
    pub scaling_path: WgcScalingPath,
}

/// Builds a seamless 512x512 tiling plan (16px overlap per interior seam) covering the exact
/// 2x upscaled canvas `(proc_w * 2, proc_h * 2)` with zero gaps and zero overlapping writes.
pub fn build_tile_plan(proc_w: u32, proc_h: u32) -> Vec<TileSpec> {
    if proc_w == 0 || proc_h == 0 {
        return Vec::new();
    }

    let x_ranges = partition_axis(proc_w);
    let y_ranges = partition_axis(proc_h);
    let mut tiles = Vec::with_capacity(x_ranges.len() * y_ranges.len());

    for &(y_start, y_end) in &y_ranges {
        let valid_h = y_end - y_start;
        let pad_top = if y_start == 0 { 0 } else { TILE_OVERLAP };
        let src_origin_y = y_start as i32 - pad_top as i32;

        for &(x_start, x_end) in &x_ranges {
            let valid_w = x_end - x_start;
            let pad_left = if x_start == 0 { 0 } else { TILE_OVERLAP };
            let src_origin_x = x_start as i32 - pad_left as i32;

            tiles.push(TileSpec {
                src_origin_x,
                src_origin_y,
                dst_x: x_start * 2,
                dst_y: y_start * 2,
                interior_w: valid_w * 2,
                interior_h: valid_h * 2,
                tile_src_off_x: pad_left * 2,
                tile_src_off_y: pad_top * 2,
            });
        }
    }
    tiles
}

/// Splits a 1D axis `[0..len)` into contiguous non-overlapping interior segments such that each
/// segment plus its interior overlap padding (`TILE_OVERLAP` on each non-border side) fits in `TILE_SIZE`.
fn partition_axis(len: u32) -> Vec<(u32, u32)> {
    if len <= TILE_SIZE {
        return vec![(0, len)];
    }
    let mut segs = Vec::new();
    let mut cur = 0u32;
    while cur < len {
        let pad_start = if cur == 0 { 0 } else { TILE_OVERLAP };
        let max_with_end_pad = TILE_SIZE - pad_start - TILE_OVERLAP;
        let max_to_border = TILE_SIZE - pad_start;
        let remaining = len - cur;
        let step = if remaining <= max_to_border {
            remaining
        } else {
            max_with_end_pad
        };
        segs.push((cur, cur + step));
        cur += step;
    }
    segs
}

/// Evaluates GPU `pre_deband_oled::analyze_frame` UAV stats `[total, hdr_gt_1_10, hf_sum, lf_sum]`.
pub fn analyze_frame_stats(
    src_w: u32,
    src_h: u32,
    is_scrgb: bool,
    stats: [u32; 4],
) -> FrameAnalysis {
    let total = stats[0].max(1) as f32;
    let hdr_pixel_ratio = if is_scrgb {
        (stats[1] as f32) / total
    } else {
        0.0
    };
    let is_native_hdr = is_scrgb && hdr_pixel_ratio > NATIVE_HDR_PIXEL_RATIO_THRESHOLD;

    let hf_ratio = if stats[3] > 0 {
        (stats[2] as f32) / (stats[3] as f32)
    } else {
        0.0
    };

    let scaling_path = if src_w >= 3200 || src_h >= 1800 {
        if is_native_hdr || hf_ratio >= SHARP_4K_HF_RATIO_THRESHOLD {
            WgcScalingPath::Enhance1x
        } else {
            // Soft 4K WGC window -> clean 2x downscale to <=1080p -> 2x DirectML -> 4K
            let proc_w = (src_w / 2).clamp(2, 1920);
            let proc_h = (src_h / 2).clamp(2, 1080);
            WgcScalingPath::DownscaleTo1080Then2x { proc_w, proc_h }
        }
    } else {
        WgcScalingPath::Direct2x {
            proc_w: src_w.max(2),
            proc_h: src_h.max(2),
        }
    };

    FrameAnalysis {
        is_native_hdr,
        hdr_pixel_ratio,
        hf_ratio,
        scaling_path,
    }
}

/// Asymmetric Auto-Crop state machine for OLED black-bar removal:
/// - Expands INSTANTLY (0 ms) when bright content appears in previously cropped bars.
/// - Shrinks ONLY after 5.0 seconds of continuous stable standard-aspect bars (`16:9`, `21:9`, `4:3`).
#[derive(Debug, Clone)]
pub struct AutoCropState {
    active_crop: CropRect,
    pending_shrink: Option<(CropRect, u64)>,
}

impl AutoCropState {
    pub fn new(full_w: u32, full_h: u32) -> Self {
        Self {
            active_crop: CropRect {
                x: 0,
                y: 0,
                width: full_w,
                height: full_h,
            },
            pending_shrink: None,
        }
    }

    pub fn active_crop(&self) -> CropRect {
        self.active_crop
    }

    pub fn update(
        &mut self,
        now_ms: u64,
        full_w: u32,
        full_h: u32,
        measured_bounds: [u32; 4],
    ) -> CropRect {
        let full = CropRect {
            x: 0,
            y: 0,
            width: full_w,
            height: full_h,
        };
        if full_w < 64 || full_h < 64 {
            self.active_crop = full;
            self.pending_shrink = None;
            return full;
        }

        // If frame resolution changed, reset immediately to full
        if self.active_crop.x + self.active_crop.width > full_w
            || self.active_crop.y + self.active_crop.height > full_h
        {
            self.active_crop = full;
            self.pending_shrink = None;
        }

        let [min_x, min_y, max_x, max_y] = measured_bounds;
        // Completely black frame (all dark scene / transition): NEVER shrink! Hold current crop.
        if min_x >= max_x || min_y >= max_y || max_x >= full_w || max_y >= full_h {
            self.pending_shrink = None;
            return self.active_crop;
        }

        let measured = CropRect {
            x: min_x & !1,
            y: min_y & !1,
            width: ((max_x - min_x + 1).min(full_w - (min_x & !1))) & !1,
            height: ((max_y - min_y + 1).min(full_h - (min_y & !1))) & !1,
        };

        // 1. Check if measured content extends OUTSIDE current active crop -> EXPAND INSTANTLY (0 ms)!
        let cur_right = self.active_crop.x + self.active_crop.width;
        let cur_bottom = self.active_crop.y + self.active_crop.height;
        let meas_right = measured.x + measured.width;
        let meas_bottom = measured.y + measured.height;

        if measured.x < self.active_crop.x
            || measured.y < self.active_crop.y
            || meas_right > cur_right
            || meas_bottom > cur_bottom
        {
            let new_x = measured.x.min(self.active_crop.x);
            let new_y = measured.y.min(self.active_crop.y);
            let new_r = meas_right.max(cur_right);
            let new_b = meas_bottom.max(cur_bottom);
            // Snap to full frame if within 16px of outer edges
            let snapped = if new_x <= 16
                && new_y <= 16
                && full_w.saturating_sub(new_r) <= 16
                && full_h.saturating_sub(new_b) <= 16
            {
                full
            } else {
                CropRect {
                    x: new_x,
                    y: new_y,
                    width: new_r - new_x,
                    height: new_b - new_y,
                }
            };
            self.active_crop = snapped;
            self.pending_shrink = None;
            return self.active_crop;
        }

        // 2. Check if measured content is a meaningful symmetric shrink matching a standard aspect ratio
        let shrink_w = self.active_crop.width.saturating_sub(measured.width);
        let shrink_h = self.active_crop.height.saturating_sub(measured.height);
        if shrink_w < 32 && shrink_h < 32 {
            self.pending_shrink = None;
            return self.active_crop;
        }

        let aspect = (measured.width as f32) / (measured.height.max(1) as f32);
        let is_standard_aspect = [16.0 / 9.0, 21.0 / 9.0, 2.39, 1.85, 4.0 / 3.0]
            .iter()
            .any(|&target| (aspect - target).abs() <= 0.12);

        if !is_standard_aspect || measured.width < full_w / 2 || measured.height < full_h / 2 {
            self.pending_shrink = None;
            return self.active_crop;
        }

        match self.pending_shrink {
            Some((prev, since_ms)) if crops_similar(prev, measured, 24) => {
                if now_ms.saturating_sub(since_ms) >= AUTO_CROP_SHRINK_DELAY_MS {
                    self.active_crop = measured;
                    self.pending_shrink = None;
                }
            }
            _ => {
                self.pending_shrink = Some((measured, now_ms));
            }
        }

        self.active_crop
    }
}

fn crops_similar(a: CropRect, b: CropRect, tol: u32) -> bool {
    a.x.abs_diff(b.x) <= tol
        && a.y.abs_diff(b.y) <= tol
        && a.width.abs_diff(b.width) <= tol
        && a.height.abs_diff(b.height) <= tol
}

// ---------------------------------------------------------------------------
// Windows Shared D3D12 + D3D11 (WGC) + DirectML Interop Engine
// ---------------------------------------------------------------------------
#[cfg(windows)]
pub fn is_device_removed_hr(hr: windows::core::HRESULT) -> bool {
    use windows::Win32::Graphics::Dxgi::{
        DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
    };
    hr == DXGI_ERROR_DEVICE_REMOVED
        || hr == DXGI_ERROR_DEVICE_RESET
        || hr == DXGI_ERROR_DEVICE_HUNG
}

#[cfg(windows)]
pub struct SharedGpuDevices {
    pub d3d12_device: windows::Win32::Graphics::Direct3D12::ID3D12Device,
    pub d3d12_queue: windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
    pub d3d12_fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    pub d3d12_fence_value: u64,
    pub fence_event: windows::Win32::Foundation::HANDLE,
    pub d3d11_device: windows::Win32::Graphics::Direct3D11::ID3D11Device5,
    pub d3d11_context: windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext4,
    pub adapter_description: String,
    pub gpu_profile: crate::gpu_profile::GpuProfile,
    pub supports_native_fp16: bool,
    pub interop_bridge: Option<D3D11ToD3D12Bridge>,
}

#[cfg(windows)]
pub struct D3D11ToD3D12Bridge {
    pub width: u32,
    pub height: u32,
    pub format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    pub d3d11_tex: windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
    pub d3d12_tex: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub d3d11_fence: windows::Win32::Graphics::Direct3D11::ID3D11Fence,
    pub d3d12_fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    pub fence_val: u64,
}

#[cfg(windows)]
impl SharedGpuDevices {
    /// Creates unified hardware D3D12 + D3D11 devices on the best discrete AMD RX 6000/7000/9000 GPU
    /// (falling back to the primary high-performance DXGI adapter if no AMD discrete GPU is present).
    pub fn new() -> Result<Self, GpuError> {
        use crate::gpu_profile::{AdapterCandidate, GpuProfile, pick_best_adapter_index};
        use windows::Win32::Graphics::Direct3D::{
            D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_12_0,
        };
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device,
            ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4,
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
            D3D12_FEATURE_D3D12_OPTIONS4, D3D12_FEATURE_DATA_D3D12_OPTIONS4,
            D3D12_FENCE_FLAG_NONE, D3D12CreateDevice, ID3D12CommandQueue, ID3D12Device,
            ID3D12Fence,
        };
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory6,
        };
        use windows::Win32::System::Threading::CreateEventW;
        use windows::core::Interface;

        let factory: IDXGIFactory6 =
            unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
                .map_err(|e| GpuError::Win32(format!("CreateDXGIFactory2: {e}")))?;

        // Enumerate all hardware adapters and prefer discrete AMD RX 9000 / 7000 / 6000 over iGPUs
        let mut adapters: Vec<(IDXGIAdapter1, AdapterCandidate)> = Vec::new();
        let mut enum_idx = 0u32;
        while let Ok(cand_adapter) = unsafe { factory.EnumAdapters1(enum_idx) } {
            if let Ok(d) = unsafe { cand_adapter.GetDesc1() } {
                let nlen = d
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(d.Description.len());
                let name = String::from_utf16_lossy(&d.Description[..nlen]);
                let is_software = (d.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
                adapters.push((
                    cand_adapter,
                    AdapterCandidate {
                        index: enum_idx,
                        name,
                        vendor_id: d.VendorId,
                        device_id: d.DeviceId,
                        dedicated_vram_bytes: d.DedicatedVideoMemory as u64,
                        is_software,
                    },
                ));
            }
            enum_idx += 1;
        }

        let candidates: Vec<AdapterCandidate> = adapters.iter().map(|(_, c)| c.clone()).collect();
        let adapter: IDXGIAdapter1 = if let Some(best_idx) = pick_best_adapter_index(&candidates)
            && let Some((chosen, _)) = adapters.into_iter().find(|(_, c)| c.index == best_idx)
        {
            chosen
        } else {
            unsafe { factory.EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) }
                .map_err(|e| GpuError::Win32(format!("EnumAdapterByGpuPreference: {e}")))?
        };

        let desc = unsafe { adapter.GetDesc1() }
            .map_err(|e| GpuError::Win32(format!("GetDesc1: {e}")))?;
        let name_len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let adapter_description = String::from_utf16_lossy(&desc.Description[..name_len]);
        let gpu_profile = GpuProfile::classify(
            &adapter_description,
            desc.VendorId,
            desc.DeviceId,
            desc.DedicatedVideoMemory as u64,
        );

        // 1. D3D12 Device + Direct Queue (shared by HLSL compute & DirectML DML1!)
        let mut d3d12_device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut d3d12_device) }
            .map_err(|e| GpuError::Win32(format!("D3D12CreateDevice: {e}")))?;
        let d3d12_device = d3d12_device
            .ok_or_else(|| GpuError::Win32("D3D12CreateDevice returned null".to_string()))?;

        let mut opts4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
        let supports_native_fp16 = unsafe {
            d3d12_device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS4,
                (&mut opts4 as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS4).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS4>() as u32,
            )
        }
        .is_ok()
            && opts4.Native16BitShaderOpsSupported.as_bool();

        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let d3d12_queue: ID3D12CommandQueue =
            unsafe { d3d12_device.CreateCommandQueue(&queue_desc) }
                .map_err(|e| GpuError::Win32(format!("CreateCommandQueue: {e}")))?;

        let d3d12_fence: ID3D12Fence =
            unsafe { d3d12_device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
                .map_err(|e| GpuError::Win32(format!("CreateFence: {e}")))?;
        let fence_event = unsafe { CreateEventW(None, false, false, None) }
            .map_err(|e| GpuError::Win32(format!("CreateEventW: {e}")))?;

        // 2. D3D11 Device5 + Context4 on the EXACT SAME adapter (for WGC + Shared NT Handle interop)
        let mut raw_d3d11: Option<ID3D11Device> = None;
        let mut raw_ctx: Option<ID3D11DeviceContext> = None;
        let feature_levels = [D3D_FEATURE_LEVEL_11_1];
        unsafe {
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                windows::Win32::Foundation::HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut raw_d3d11),
                None,
                Some(&mut raw_ctx),
            )
        }
        .map_err(|e| GpuError::Win32(format!("D3D11CreateDevice: {e}")))?;

        let d3d11_device: ID3D11Device5 = raw_d3d11
            .ok_or_else(|| GpuError::Win32("D3D11CreateDevice returned null".to_string()))?
            .cast()
            .map_err(|e| GpuError::Win32(format!("cast ID3D11Device5: {e}")))?;
        let d3d11_context: ID3D11DeviceContext4 = raw_ctx
            .ok_or_else(|| GpuError::Win32("D3D11 context null".to_string()))?
            .cast()
            .map_err(|e| GpuError::Win32(format!("cast ID3D11DeviceContext4: {e}")))?;

        Ok(Self {
            d3d12_device,
            d3d12_queue,
            d3d12_fence,
            d3d12_fence_value: 0,
            fence_event,
            d3d11_device,
            d3d11_context,
            adapter_description,
            gpu_profile,
            supports_native_fp16,
            interop_bridge: None,
        })
    }

    /// Ensures a zero-copy D3D11 (WGC) -> D3D12 Shared NT Handle texture & shared fence bridge
    /// exists for the requested `(width, height, format)`.
    pub fn ensure_wgc_interop_bridge(
        &mut self,
        width: u32,
        height: u32,
        format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    ) -> Result<&mut D3D11ToD3D12Bridge, GpuError> {
        let reuse = self
            .interop_bridge
            .as_ref()
            .is_some_and(|b| b.width == width && b.height == height && b.format == format);
        if !reuse {
            self.interop_bridge = None;
            let bridge = D3D11ToD3D12Bridge::create(
                &self.d3d11_device,
                &self.d3d12_device,
                width,
                height,
                format,
            )?;
            self.interop_bridge = Some(bridge);
        }
        self.interop_bridge
            .as_mut()
            .ok_or_else(|| GpuError::Win32("interop bridge missing".to_string()))
    }

    /// Waits for all queued D3D12 GPU work to complete cleanly.
    pub fn flush_d3d12(&mut self) -> Result<(), GpuError> {
        use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};

        self.d3d12_fence_value += 1;
        let target = self.d3d12_fence_value;
        unsafe { self.d3d12_queue.Signal(&self.d3d12_fence, target) }
            .map_err(|e| map_d3d_err("Signal", e))?;

        if unsafe { self.d3d12_fence.GetCompletedValue() } < target {
            unsafe {
                self.d3d12_fence
                    .SetEventOnCompletion(target, self.fence_event)
            }
            .map_err(|e| map_d3d_err("SetEventOnCompletion", e))?;
            unsafe { WaitForSingleObject(self.fence_event, INFINITE) };
        }
        Ok(())
    }

    /// Game Yield / Idle VRAM release invariant:
    /// 1. Flushes D3D12 queue & releases shared WGC interop bridge.
    /// 2. Calls `ID3D12Device::Evict()` on any caller-supplied pageable D3D12 resources.
    /// 3. Calls `IDXGIDevice3::Trim()` on the D3D11 WGC device to hand all 16 GB VRAM back to games!
    pub fn suspend_and_trim_vram(
        &mut self,
        evict_objects: &[Option<windows::Win32::Graphics::Direct3D12::ID3D12Pageable>],
    ) {
        use windows::Win32::Graphics::Dxgi::IDXGIDevice3;
        use windows::core::Interface;

        let _ = self.flush_d3d12();
        self.interop_bridge = None;

        if !evict_objects.is_empty() {
            let _ = unsafe { self.d3d12_device.Evict(evict_objects) };
        }
        if let Ok(dxgi_dev) = self.d3d11_device.cast::<IDXGIDevice3>() {
            unsafe {
                dxgi_dev.Trim();
            }
        }
    }
}

#[cfg(windows)]
impl Drop for SharedGpuDevices {
    fn drop(&mut self) {
        let _ = self.flush_d3d12();
        self.interop_bridge = None;
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.fence_event);
        }
    }
}

#[cfg(windows)]
impl D3D11ToD3D12Bridge {
    pub fn create(
        d3d11_device: &windows::Win32::Graphics::Direct3D11::ID3D11Device5,
        d3d12_device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
        width: u32,
        height: u32,
        format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    ) -> Result<Self, GpuError> {
        use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL};
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_BIND_SHADER_RESOURCE, D3D11_FENCE_FLAG_SHARED, D3D11_RESOURCE_MISC_SHARED,
            D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
            ID3D11Fence, ID3D11Texture2D,
        };
        use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, ID3D12Resource};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::IDXGIResource1;
        use windows::core::{Interface, PCWSTR};

        // 1. Shared NT-Handle D3D11 texture (zero-copy into D3D12!)
        let tex_desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32,
        };

        let mut d3d11_tex: Option<ID3D11Texture2D> = None;
        unsafe { d3d11_device.CreateTexture2D(&tex_desc, None, Some(&mut d3d11_tex)) }
            .map_err(|e| GpuError::Win32(format!("CreateTexture2D(SHARED_NTHANDLE): {e}")))?;
        let d3d11_tex = d3d11_tex
            .ok_or_else(|| GpuError::Win32("CreateTexture2D returned null".to_string()))?;

        let dxgi_res: IDXGIResource1 = d3d11_tex
            .cast()
            .map_err(|e| GpuError::Win32(format!("cast IDXGIResource1: {e}")))?;
        let tex_handle = unsafe {
            dxgi_res.CreateSharedHandle(None, GENERIC_ALL.0, PCWSTR::null())
        }
        .map_err(|e| GpuError::Win32(format!("CreateSharedHandle(tex): {e}")))?;

        let mut d3d12_tex: Option<ID3D12Resource> = None;
        let open_res = unsafe { d3d12_device.OpenSharedHandle(tex_handle, &mut d3d12_tex) };
        unsafe {
            let _ = CloseHandle(tex_handle);
        }
        open_res.map_err(|e| GpuError::Win32(format!("D3D12 OpenSharedHandle(tex): {e}")))?;
        let d3d12_tex = d3d12_tex
            .ok_or_else(|| GpuError::Win32("OpenSharedHandle(tex) returned null".to_string()))?;

        // 2. Shared NT-Handle Fence (D3D11 Signal -> D3D12 Queue Wait, 0 CPU stall!)
        let mut d3d11_fence: Option<ID3D11Fence> = None;
        unsafe { d3d11_device.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut d3d11_fence) }
            .map_err(|e| GpuError::Win32(format!("D3D11 CreateFence(SHARED): {e}")))?;
        let d3d11_fence = d3d11_fence
            .ok_or_else(|| GpuError::Win32("D3D11 CreateFence returned null".to_string()))?;

        let fence_handle = unsafe {
            d3d11_fence.CreateSharedHandle(None, GENERIC_ALL.0, PCWSTR::null())
        }
        .map_err(|e| GpuError::Win32(format!("Fence CreateSharedHandle: {e}")))?;

        let mut d3d12_fence: Option<ID3D12Fence> = None;
        let open_fence = unsafe { d3d12_device.OpenSharedHandle(fence_handle, &mut d3d12_fence) };
        unsafe {
            let _ = CloseHandle(fence_handle);
        }
        open_fence.map_err(|e| GpuError::Win32(format!("D3D12 OpenSharedHandle(fence): {e}")))?;
        let d3d12_fence = d3d12_fence
            .ok_or_else(|| GpuError::Win32("OpenSharedHandle(fence) returned null".to_string()))?;

        Ok(Self {
            width,
            height,
            format,
            d3d11_tex,
            d3d12_tex,
            d3d11_fence,
            d3d12_fence,
            fence_val: 0,
        })
    }

    /// Copies a captured WGC D3D11 texture into the shared surface and synchronizes D3D12 queue via GPU fence.
    pub fn copy_wgc_frame_to_d3d12(
        &mut self,
        d3d11_ctx: &windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext4,
        d3d12_queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
        wgc_surface: &windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
    ) -> Result<(), GpuError> {
        self.fence_val += 1;
        let next_val = self.fence_val;
        unsafe {
            d3d11_ctx.CopyResource(&self.d3d11_tex, wgc_surface);
            d3d11_ctx
                .Signal(&self.d3d11_fence, next_val)
                .map_err(|e| map_d3d_err("D3D11Context::Signal", e))?;
            d3d11_ctx.Flush();
            d3d12_queue
                .Wait(&self.d3d12_fence, next_val)
                .map_err(|e| map_d3d_err("D3D12Queue::Wait", e))?;
        }
        Ok(())
    }
}

#[cfg(windows)]
fn map_d3d_err(op: &str, err: windows::core::Error) -> GpuError {
    if is_device_removed_hr(err.code()) {
        GpuError::DeviceRemoved(format!("{op}: {err}"))
    } else {
        GpuError::Win32(format!("{op}: {err}"))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn tile_plan_covers_exact_2x_canvas_with_zero_gaps_and_zero_overlaps() {
        for (w, h, expected_tiles) in [(480, 360, 1), (1280, 720, 6), (1920, 1080, 12)] {
            let tiles = build_tile_plan(w, h);
            assert_eq!(tiles.len(), expected_tiles, "tile count for {w}x{h}");

            let out_w = w * 2;
            let out_h = h * 2;
            let mut total_area = 0u64;
            for t in &tiles {
                assert!(t.dst_x + t.interior_w <= out_w);
                assert!(t.dst_y + t.interior_h <= out_h);
                assert!(t.tile_src_off_x + t.interior_w <= TILE_SIZE * 2);
                assert!(t.tile_src_off_y + t.interior_h <= TILE_SIZE * 2);
                total_area += u64::from(t.interior_w) * u64::from(t.interior_h);
            }
            assert_eq!(
                total_area,
                u64::from(out_w) * u64::from(out_h),
                "output coverage mismatch for {w}x{h}"
            );
        }
    }

    #[test]
    fn detects_native_hdr_above_1_percent_scrgb_and_routes_4k_soft_vs_sharp() {
        let hdr = analyze_frame_stats(3840, 2160, true, [10_000, 200, 5_000, 10_000]);
        assert!(hdr.is_native_hdr);
        assert_eq!(hdr.scaling_path, WgcScalingPath::Enhance1x);

        let soft_4k = analyze_frame_stats(3840, 2160, true, [10_000, 10, 800, 10_000]);
        assert!(!soft_4k.is_native_hdr);
        assert_eq!(
            soft_4k.scaling_path,
            WgcScalingPath::DownscaleTo1080Then2x {
                proc_w: 1920,
                proc_h: 1080
            }
        );

        let sharp_4k = analyze_frame_stats(3840, 2160, true, [10_000, 5, 4_000, 10_000]);
        assert!(!sharp_4k.is_native_hdr);
        assert_eq!(sharp_4k.scaling_path, WgcScalingPath::Enhance1x);
    }

    #[test]
    fn asymmetric_auto_crop_expands_instantly_and_waits_5s_before_shrinking() {
        let mut crop = AutoCropState::new(3840, 2160);
        let letterbox_bounds = [0, 276, 3839, 1883];

        assert_eq!(crop.update(0, 3840, 2160, letterbox_bounds).height, 2160);
        assert_eq!(
            crop.update(4_999, 3840, 2160, letterbox_bounds).height,
            2160
        );

        let shrunk = crop.update(5_000, 3840, 2160, letterbox_bounds);
        assert!(shrunk.y >= 260 && shrunk.height <= 1650);

        let expanded = crop.update(5_016, 3840, 2160, [0, 0, 3839, 2159]);
        assert_eq!(
            expanded,
            CropRect {
                x: 0,
                y: 0,
                width: 3840,
                height: 2160
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn shared_d3d11_d3d12_interop_bridge_and_vram_trim_work_on_rx9070() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT;

        let mut devs = SharedGpuDevices::new().expect("create shared D3D12 + D3D11 devices");
        assert!(
            !devs.adapter_description.is_empty(),
            "adapter description should not be empty"
        );
        let _bridge = devs
            .ensure_wgc_interop_bridge(1920, 1080, DXGI_FORMAT_R16G16B16A16_FLOAT)
            .expect("create D3D11->D3D12 SHARED_NTHANDLE bridge");
        devs.suspend_and_trim_vram(&[]);
    }
}
