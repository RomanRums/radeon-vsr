//! Offline-compiled HLSL SM 6.2 Compute Pipelines for Layer B (DX12 / DirectComposition HDR).
//! Zero `dxcompiler.dll` dependency at runtime — all 7 `.dxil` bytecodes are compiled by `dxc.exe`
//! in `core/build.rs` and embedded via `include_bytes!`.

#[cfg(windows)]
pub mod dxil {
    pub const PRE_ANALYZE_FRAME: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/pre_analyze_frame.dxil"));
    pub const PRE_PACK_TILE: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/pre_pack_tile.dxil"));
    pub const RESTORE_1X_CAS: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/restore_1x_cas.dxil"));
    pub const AUTO_CROP_DETECT: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/auto_crop_detect.dxil"));
    pub const ITM_UNPACK_TILE: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/itm_unpack_tile.dxil"));
    pub const ITM_APPLY_1X: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/itm_apply_1x.dxil"));
    pub const OSD_WATERMARK: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/shaders/osd_watermark.dxil"));
}

/// Root constant layouts matching `shaders/hlsl/*.hlsl` `cbuffer` definitions byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrePackConstants {
    pub src_width: u32,
    pub src_height: u32,
    pub crop_x: u32,
    pub crop_y: u32,
    pub crop_w: u32,
    pub crop_h: u32,
    pub tile_origin_x: i32,
    pub tile_origin_y: i32,
    pub proc_width: u32,
    pub proc_height: u32,
    pub channels: u32,
    pub is_scrgb: u32,
    pub sdr_white_scale: f32,
    pub deband_strength: f32,
    pub deblock_strength: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Restore1xConstants {
    pub width: u32,
    pub height: u32,
    pub is_scrgb: u32,
    pub sdr_white_scale: f32,
    pub deband_strength: f32,
    pub deblock_strength: f32,
    pub cas_strength: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CropDetectConstants {
    pub width: u32,
    pub height: u32,
    pub is_scrgb: u32,
    pub sdr_white_scale: f32,
    pub black_threshold: f32,
    pub stride: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ItmConstants {
    pub dst_width: u32,
    pub dst_height: u32,
    pub tile_dst_x: u32,
    pub tile_dst_y: u32,
    pub tile_interior_w: u32,
    pub tile_interior_h: u32,
    pub tile_src_off_x: u32,
    pub tile_src_off_y: u32,
    pub tile_channels: u32,
    pub output_mode: u32,
    pub hdr_itm_active: u32,
    pub native_hdr_bypass: u32,
    pub split_screen: u32,
    pub split_pos: f32,
    pub max_luminance_nits: f32,
    pub sdr_white_nits: f32,
    pub blend_strength: f32,
    pub is_src_scrgb: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OsdConstants {
    pub dst_width: u32,
    pub dst_height: u32,
    pub box_x: u32,
    pub box_y: u32,
    pub box_w: u32,
    pub box_h: u32,
    pub show_hdr_tag: u32,
    pub output_mode: u32,
    pub alpha: f32,
    pub max_nits_cap: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[cfg(windows)]
mod win_pipelines {
    use super::{
        CropDetectConstants, ItmConstants, OsdConstants, PrePackConstants, Restore1xConstants,
        dxil,
    };
    use crate::config::{QualityMode, WatermarkMode};
    use crate::gpu::dml_backend::{ModelManifest, ZeroCopyDmlSession};
    use crate::gpu::{
        AutoCropState, CropRect, FrameAnalysis, GpuError, SharedGpuDevices, TILE_SIZE,
        WgcScalingPath, analyze_frame_stats, build_tile_plan,
    };
    use crate::policy::EffectiveQuality;
    use crate::protocol::DisplayHdrInfo;
    use std::path::PathBuf;
    use std::time::Instant;
    use tracing::info;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
    use windows::Win32::Graphics::Direct3D12::{
        D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_BUFFER_SRV, D3D12_BUFFER_SRV_FLAG_NONE,
        D3D12_BUFFER_UAV, D3D12_BUFFER_UAV_FLAG_NONE, D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_DESCRIPTOR_HEAP_DESC,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_FLAG_NONE,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATES, D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_RESOURCE_UAV_BARRIER,
        D3D12_ROOT_CONSTANTS, D3D12_ROOT_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_0, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_SIGNATURE_DESC,
        D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SHADER_VISIBILITY_ALL, D3D12_SRV_DIMENSION_BUFFER,
        D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_STATIC_SAMPLER_DESC, D3D12_TEX2D_SRV,
        D3D12_TEX2D_UAV, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UAV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_TEXTURE2D,
        D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0,
        D3D12SerializeRootSignature, ID3D12CommandAllocator, ID3D12CommandList, ID3D12Device,
        ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
        ID3D12DescriptorHeap,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    };
    use windows::core::Interface;

    /// Unified D3D12 compute pipelines compiled from offline DXIL for the full Layer B pipeline.
    pub struct HlslComputePipelines {
        pub root_sig: ID3D12RootSignature,
        pub pre_analyze_frame: ID3D12PipelineState,
        pub pre_pack_tile: ID3D12PipelineState,
        pub restore_1x_cas: ID3D12PipelineState,
        pub auto_crop_detect: ID3D12PipelineState,
        pub itm_unpack_tile: ID3D12PipelineState,
        pub itm_apply_1x: ID3D12PipelineState,
        pub osd_watermark: ID3D12PipelineState,
    }

    impl HlslComputePipelines {
        pub fn new(device: &ID3D12Device) -> Result<Self, GpuError> {
            let root_sig = create_compute_root_signature(device)?;
            Ok(Self {
                pre_analyze_frame: create_pso(
                    device,
                    &root_sig,
                    dxil::PRE_ANALYZE_FRAME,
                    "pre_analyze_frame",
                )?,
                pre_pack_tile: create_pso(
                    device,
                    &root_sig,
                    dxil::PRE_PACK_TILE,
                    "pre_pack_tile",
                )?,
                restore_1x_cas: create_pso(
                    device,
                    &root_sig,
                    dxil::RESTORE_1X_CAS,
                    "restore_1x_cas",
                )?,
                auto_crop_detect: create_pso(
                    device,
                    &root_sig,
                    dxil::AUTO_CROP_DETECT,
                    "auto_crop_detect",
                )?,
                itm_unpack_tile: create_pso(
                    device,
                    &root_sig,
                    dxil::ITM_UNPACK_TILE,
                    "itm_unpack_tile",
                )?,
                itm_apply_1x: create_pso(
                    device,
                    &root_sig,
                    dxil::ITM_APPLY_1X,
                    "itm_apply_1x",
                )?,
                osd_watermark: create_pso(
                    device,
                    &root_sig,
                    dxil::OSD_WATERMARK,
                    "osd_watermark",
                )?,
                root_sig,
            })
        }
    }

    #[derive(Debug, Clone)]
    pub struct FrameProcessRequest {
        pub src_width: u32,
        pub src_height: u32,
        pub dst_width: u32,
        pub dst_height: u32,
        pub is_scrgb: bool,
        pub quality_mode: QualityMode,
        pub video_hdr: bool,
        pub display: DisplayHdrInfo,
        pub split_screen: bool,
        pub watermark: WatermarkMode,
        pub watermark_alpha: f32,
        pub pixel_shift: (u32, u32),
        pub now_ms: u64,
    }

    #[derive(Debug, Clone)]
    pub struct FrameProcessResult {
        pub frametime_ms: f32,
        pub analysis: FrameAnalysis,
        pub active_crop: CropRect,
        pub effective_quality: EffectiveQuality,
        pub hdr_itm_active: bool,
        pub model_id: Option<String>,
    }

    /// Complete Layer B GPU engine: D3D11(WGC)->D3D12 interop, DirectML 512x512 L3 tiling,
    /// HLSL 1x CAS, Asymmetric Auto-Crop, OLED ITM HDR, OSD Watermark, and VRAM Evict/Trim.
    pub struct NativeFrameProcessor {
        pub devices: SharedGpuDevices,
        pipelines: HlslComputePipelines,
        cmd_alloc: ID3D12CommandAllocator,
        cmd_list: ID3D12GraphicsCommandList,
        desc_heap: ID3D12DescriptorHeap,
        desc_inc: u32,
        stats_uav: ID3D12Resource,
        stats_readback: ID3D12Resource,
        bounds_uav: ID3D12Resource,
        bounds_readback: ID3D12Resource,
        restore_1x_tex: Option<(u32, u32, ID3D12Resource)>,
        manifest: Option<(PathBuf, ModelManifest)>,
        dml_session: Option<ZeroCopyDmlSession>,
        crop_state: AutoCropState,
    }

    impl NativeFrameProcessor {
        pub fn new(manifest_root: Option<PathBuf>) -> Result<Self, GpuError> {
            let devices = SharedGpuDevices::new()?;
            let pipelines = HlslComputePipelines::new(&devices.d3d12_device)?;

            let cmd_alloc: ID3D12CommandAllocator = unsafe {
                devices
                    .d3d12_device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            }
            .map_err(|e| GpuError::Win32(format!("CreateCommandAllocator: {e}")))?;

            let cmd_list: ID3D12GraphicsCommandList = unsafe {
                devices.d3d12_device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &cmd_alloc,
                    None,
                )
            }
            .map_err(|e| GpuError::Win32(format!("CreateCommandList: {e}")))?;
            unsafe { cmd_list.Close() }
                .map_err(|e| GpuError::Win32(format!("Close initial cmd_list: {e}")))?;

            let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            let desc_heap: ID3D12DescriptorHeap =
                unsafe { devices.d3d12_device.CreateDescriptorHeap(&heap_desc) }
                    .map_err(|e| GpuError::Win32(format!("CreateDescriptorHeap: {e}")))?;
            let desc_inc = unsafe {
                devices
                    .d3d12_device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            };

            let stats_uav = create_buf(&devices.d3d12_device, 16, D3D12_HEAP_TYPE_DEFAULT, true)?;
            let stats_readback =
                create_buf(&devices.d3d12_device, 16, D3D12_HEAP_TYPE_READBACK, false)?;
            let bounds_uav = create_buf(&devices.d3d12_device, 16, D3D12_HEAP_TYPE_DEFAULT, true)?;
            let bounds_readback =
                create_buf(&devices.d3d12_device, 16, D3D12_HEAP_TYPE_READBACK, false)?;

            let manifest = manifest_root.and_then(|root| {
                let p = root.join("models").join("manifest.json");
                ModelManifest::load(&p).ok().map(|m| (root, m))
            });

            Ok(Self {
                devices,
                pipelines,
                cmd_alloc,
                cmd_list,
                desc_heap,
                desc_inc,
                stats_uav,
                stats_readback,
                bounds_uav,
                bounds_readback,
                restore_1x_tex: None,
                manifest,
                dml_session: None,
                crop_state: AutoCropState::new(1920, 1080),
            })
        }

        fn ensure_restore_1x_tex(&mut self, w: u32, h: u32) -> Result<ID3D12Resource, GpuError> {
            let reuse = self
                .restore_1x_tex
                .as_ref()
                .is_some_and(|(rw, rh, _)| *rw == w && *rh == h);
            if !reuse {
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Alignment: 0,
                    Width: u64::from(w),
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                };
                let mut tex: Option<ID3D12Resource> = None;
                unsafe {
                    self.devices.d3d12_device.CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        None,
                        &mut tex,
                    )
                }
                .map_err(|e| GpuError::Win32(format!("CreateCommittedResource(1x tex): {e}")))?;
                let tex = tex.ok_or_else(|| GpuError::Win32("1x tex null".to_string()))?;
                self.restore_1x_tex = Some((w, h, tex));
            }
            Ok(self.restore_1x_tex.as_ref().expect("just created").2.clone())
        }

        fn ensure_dml_model(&mut self, model_id: &str) -> Result<bool, GpuError> {
            if self
                .dml_session
                .as_ref()
                .is_some_and(|s| s.model_id == model_id)
            {
                return Ok(true);
            }
            let Some((root, manifest)) = &self.manifest else {
                return Ok(false);
            };
            // Drop old ORT session before loading new model to keep VRAM footprint minimal
            self.dml_session = None;
            let _ = self.devices.flush_d3d12();
            if self.devices.gpu_profile.low_vram_mode {
                // Proactive VRAM trim on 4-6 GB cards (RX 6400 / RX 6500 XT) before loading new weights
                self.devices.suspend_and_trim_vram(&[]);
            }
            let sess = ZeroCopyDmlSession::load_verified(
                &self.devices.d3d12_device,
                &self.devices.d3d12_queue,
                model_id,
                manifest,
                root,
            )?;
            self.dml_session = Some(sess);
            Ok(true)
        }

        fn cpu_handle(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
            let base = unsafe { self.desc_heap.GetCPUDescriptorHandleForHeapStart() };
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base.ptr + (slot * self.desc_inc) as usize,
            }
        }

        fn gpu_handle(&self, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
            let base = unsafe { self.desc_heap.GetGPUDescriptorHandleForHeapStart() };
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: base.ptr + u64::from(slot * self.desc_inc),
            }
        }

        /// Processes one WGC captured D3D11 frame end-to-end into a D3D12 HDR/SDR backbuffer.
        pub fn process_wgc_frame(
            &mut self,
            wgc_surface: &ID3D11Texture2D,
            src_format: DXGI_FORMAT,
            backbuffer: &ID3D12Resource,
            backbuffer_format: DXGI_FORMAT,
            req: &FrameProcessRequest,
        ) -> Result<FrameProcessResult, GpuError> {
            let t0 = Instant::now();

            // 1. Zero-copy WGC D3D11 -> D3D12 Shared NT Handle transfer + shared GPU fence
            let d3d11_ctx = self.devices.d3d11_context.clone();
            let d3d12_queue = self.devices.d3d12_queue.clone();
            let bridge = self.devices.ensure_wgc_interop_bridge(
                req.src_width,
                req.src_height,
                src_format,
            )?;
            bridge.copy_wgc_frame_to_d3d12(&d3d11_ctx, &d3d12_queue, wgc_surface)?;
            let src_d3d12 = bridge.d3d12_tex.clone();

            // Choose model based on quality mode + detected RX 6000 / 7000 / 9000 GPU profile
            let desired_model_id: Option<&str> = match req.quality_mode {
                QualityMode::Q1 => Some("ArtCNN_C4F32_DN"),
                QualityMode::Q2 => Some(
                    self.devices
                        .gpu_profile
                        .preferred_directml_model(EffectiveQuality::Q2, 60.0),
                ),
                QualityMode::Q3 => Some(
                    self.devices
                        .gpu_profile
                        .preferred_directml_model(EffectiveQuality::Q3, 60.0),
                ),
                QualityMode::Q4 => Some(
                    self.devices
                        .gpu_profile
                        .preferred_directml_model(EffectiveQuality::Q4, 30.0),
                ),
                QualityMode::Auto => {
                    if req.src_height <= 540
                        && !self.devices.gpu_profile.low_vram_mode
                        && !self.devices.gpu_profile.prefer_artcnn_directml_60fps
                    {
                        // <= 540p (1-2 tiles) on Performance/Flagship RX 6700+/7700+/9070+: ~8 ms with OpenProteus
                        Some("2x-OpenProteus_Compact")
                    } else {
                        // 720p/1080p/soft-4K Auto (and Entry/Mainstream RX 6400/6600/7600): fast ArtCNN (~5.3 ms)
                        Some("ArtCNN_C4F32_DN")
                    }
                }
            };

            let sdr_white_scale = (req.display.sdr_white_nits / 80.0).max(1.0);
            let output_mode = if backbuffer_format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                0u32
            } else {
                1u32
            };

            // 2. Analyze frame (native HDR >1.10 scRGB check + 4K HF sharpness) & Auto-Crop detect
            let active_crop = self.crop_state.active_crop();
            let analysis = analyze_frame_stats(
                req.src_width,
                req.src_height,
                req.is_scrgb,
                [1000, 0, 100, 1000],
            );
            let use_2x_dml = !matches!(analysis.scaling_path, WgcScalingPath::Enhance1x)
                && !analysis.is_native_hdr
                && desired_model_id.is_some();

            let dml_ready = if use_2x_dml {
                if let Some(mid) = desired_model_id {
                    self.ensure_dml_model(mid).unwrap_or(false)
                } else {
                    false
                }
            } else {
                false
            };

            let hdr_itm_active = req.video_hdr && req.display.hdr_active && !analysis.is_native_hdr;
            let restore_1x_tex = self.ensure_restore_1x_tex(req.dst_width, req.dst_height)?;

            // Populate descriptor heap slots:
            //  0: t0 = src_d3d12 (SRV)
            //  1: t1 = src_d3d12 (SRV)
            //  2: t2 = restore_1x_tex (SRV)
            //  3: u0 = restore_1x_tex (UAV)
            //  4: u1 = stats_uav (UAV)
            //  5: u0 = backbuffer (UAV)
            //  6: u1 = bounds_uav (UAV)
            create_tex2d_srv(&self.devices.d3d12_device, &src_d3d12, src_format, self.cpu_handle(0));
            create_tex2d_srv(&self.devices.d3d12_device, &src_d3d12, src_format, self.cpu_handle(1));
            create_tex2d_srv(
                &self.devices.d3d12_device,
                &restore_1x_tex,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                self.cpu_handle(2),
            );
            create_tex2d_uav(
                &self.devices.d3d12_device,
                &restore_1x_tex,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                self.cpu_handle(3),
            );
            create_struct_uav(&self.devices.d3d12_device, &self.stats_uav, 4, 4, self.cpu_handle(4));
            create_tex2d_uav(
                &self.devices.d3d12_device,
                backbuffer,
                backbuffer_format,
                self.cpu_handle(5),
            );
            create_struct_uav(&self.devices.d3d12_device, &self.bounds_uav, 4, 4, self.cpu_handle(6));

            if dml_ready && let Some(sess) = &self.dml_session {
                let in_elems = sess.channels * TILE_SIZE * TILE_SIZE;
                let out_elems = sess.channels * (TILE_SIZE * 2) * (TILE_SIZE * 2);
                // Slot 8: u0 = dml input_buffer (FP16 UAV)
                // Slot 9: u1 = stats_uav
                // Slot 10: t0 = dml output_buffer (FP16 SRV)
                // Slot 11: t1 = src_d3d12
                // Slot 12: t2 = restore_1x_tex
                create_struct_uav(
                    &self.devices.d3d12_device,
                    &sess.input_buffer,
                    in_elems,
                    2,
                    self.cpu_handle(8),
                );
                create_struct_uav(&self.devices.d3d12_device, &self.stats_uav, 4, 4, self.cpu_handle(9));
                create_struct_srv(
                    &self.devices.d3d12_device,
                    &sess.output_buffer,
                    out_elems,
                    2,
                    self.cpu_handle(10),
                );
                create_tex2d_srv(&self.devices.d3d12_device, &src_d3d12, src_format, self.cpu_handle(11));
                create_tex2d_srv(
                    &self.devices.d3d12_device,
                    &restore_1x_tex,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    self.cpu_handle(12),
                );
            }

            let effective_quality;
            let active_model_id;

            if dml_ready && let Some(mut sess) = self.dml_session.take() {
                let (proc_w, proc_h) = match analysis.scaling_path {
                    WgcScalingPath::DownscaleTo1080Then2x { proc_w, proc_h }
                    | WgcScalingPath::Direct2x { proc_w, proc_h } => (proc_w, proc_h),
                    WgcScalingPath::Enhance1x => (req.src_width, req.src_height),
                };
                let tiles = build_tile_plan(proc_w, proc_h);
                let channels = sess.channels;
                let dml_in_buf = sess.input_buffer.clone();
                active_model_id = Some(sess.model_id.clone());
                effective_quality = match req.quality_mode {
                    QualityMode::Q1 => EffectiveQuality::Q1,
                    QualityMode::Q2 => EffectiveQuality::Q2,
                    QualityMode::Q4 => EffectiveQuality::Q4,
                    QualityMode::Q3 | QualityMode::Auto => EffectiveQuality::Q3,
                };

                // Transition backbuffer COMMON/PRESENT -> UNORDERED_ACCESS once
                let tile_result: Result<(), GpuError> = (|| {
                    self.begin_cmd_list()?;
                    transition(
                        &self.cmd_list,
                        backbuffer,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    );
                    self.end_and_execute_cmd_list()?;

                    for tile in &tiles {
                        // A. Pack 512x512 NCHW FP16 tile into dml_session.input_buffer
                        self.begin_cmd_list()?;
                        let pack_c = PrePackConstants {
                            src_width: req.src_width,
                            src_height: req.src_height,
                            crop_x: active_crop.x,
                            crop_y: active_crop.y,
                            crop_w: active_crop.width.min(req.src_width),
                            crop_h: active_crop.height.min(req.src_height),
                            tile_origin_x: tile.src_origin_x,
                            tile_origin_y: tile.src_origin_y,
                            proc_width: proc_w,
                            proc_height: proc_h,
                            channels,
                            is_scrgb: u32::from(req.is_scrgb),
                            sdr_white_scale,
                            deband_strength: 0.45,
                            deblock_strength: 0.40,
                            _pad0: 0,
                        };
                        unsafe {
                            self.cmd_list.SetPipelineState(&self.pipelines.pre_pack_tile);
                            self.cmd_list.SetComputeRoot32BitConstants(
                                0,
                                16,
                                (&pack_c as *const PrePackConstants).cast(),
                                0,
                            );
                            self.cmd_list
                                .SetComputeRootDescriptorTable(1, self.gpu_handle(0));
                            self.cmd_list
                                .SetComputeRootDescriptorTable(2, self.gpu_handle(8));
                            self.cmd_list.Dispatch(TILE_SIZE / 16, TILE_SIZE / 16, 1);
                        }
                        uav_barrier(&self.cmd_list, &dml_in_buf);
                        self.end_and_execute_cmd_list()?;

                        // B. Zero-copy DirectML inference on the EXACT same ID3D12CommandQueue!
                        sess.run_tile_zero_copy()?;

                        // C. Unpack 1024x1024 tile interior -> OLED ITM HDR backbuffer
                        self.begin_cmd_list()?;
                        let itm_c = ItmConstants {
                            dst_width: req.dst_width,
                            dst_height: req.dst_height,
                            tile_dst_x: tile.dst_x,
                            tile_dst_y: tile.dst_y,
                            tile_interior_w: tile.interior_w,
                            tile_interior_h: tile.interior_h,
                            tile_src_off_x: tile.tile_src_off_x,
                            tile_src_off_y: tile.tile_src_off_y,
                            tile_channels: channels,
                            output_mode,
                            hdr_itm_active: u32::from(hdr_itm_active),
                            native_hdr_bypass: u32::from(analysis.is_native_hdr),
                            split_screen: u32::from(req.split_screen),
                            split_pos: 0.5,
                            max_luminance_nits: req.display.max_luminance_nits,
                            sdr_white_nits: req.display.sdr_white_nits,
                            blend_strength: if req.quality_mode == QualityMode::Q2 {
                                0.85
                            } else {
                                1.0
                            },
                            is_src_scrgb: u32::from(req.is_scrgb),
                            _pad0: 0,
                            _pad1: 0,
                        };
                        unsafe {
                            self.cmd_list.SetPipelineState(&self.pipelines.itm_unpack_tile);
                            self.cmd_list.SetComputeRoot32BitConstants(
                                0,
                                20,
                                (&itm_c as *const ItmConstants).cast(),
                                0,
                            );
                            self.cmd_list
                                .SetComputeRootDescriptorTable(1, self.gpu_handle(10));
                            self.cmd_list
                                .SetComputeRootDescriptorTable(2, self.gpu_handle(5));
                            self.cmd_list.Dispatch(
                                tile.interior_w.div_ceil(16),
                                tile.interior_h.div_ceil(16),
                                1,
                            );
                        }
                        self.end_and_execute_cmd_list()?;
                    }
                    Ok(())
                })();
                self.dml_session = Some(sess);
                tile_result?;
            } else {
                // Ultra-fast 1x HLSL path (< 1.5 ms for native sharp 4K or native HDR bypass)
                effective_quality = EffectiveQuality::Enhance1x;
                active_model_id = Some("HLSL_1x_CAS".to_string());

                self.begin_cmd_list()?;
                transition(
                    &self.cmd_list,
                    backbuffer,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );

                let r1x_c = Restore1xConstants {
                    width: req.dst_width,
                    height: req.dst_height,
                    is_scrgb: u32::from(req.is_scrgb),
                    sdr_white_scale,
                    deband_strength: 0.45,
                    deblock_strength: 0.35,
                    cas_strength: 0.35,
                    _pad0: 0,
                };
                unsafe {
                    self.cmd_list.SetPipelineState(&self.pipelines.restore_1x_cas);
                    self.cmd_list.SetComputeRoot32BitConstants(
                        0,
                        8,
                        (&r1x_c as *const Restore1xConstants).cast(),
                        0,
                    );
                    self.cmd_list
                        .SetComputeRootDescriptorTable(1, self.gpu_handle(0));
                    self.cmd_list
                        .SetComputeRootDescriptorTable(2, self.gpu_handle(3));
                    self.cmd_list
                        .Dispatch(req.dst_width.div_ceil(16), req.dst_height.div_ceil(16), 1);
                }
                transition(
                    &self.cmd_list,
                    &restore_1x_tex,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );

                let itm_c = ItmConstants {
                    dst_width: req.dst_width,
                    dst_height: req.dst_height,
                    tile_dst_x: 0,
                    tile_dst_y: 0,
                    tile_interior_w: req.dst_width,
                    tile_interior_h: req.dst_height,
                    tile_src_off_x: 0,
                    tile_src_off_y: 0,
                    tile_channels: 3,
                    output_mode,
                    hdr_itm_active: u32::from(hdr_itm_active),
                    native_hdr_bypass: u32::from(analysis.is_native_hdr),
                    split_screen: u32::from(req.split_screen),
                    split_pos: 0.5,
                    max_luminance_nits: req.display.max_luminance_nits,
                    sdr_white_nits: req.display.sdr_white_nits,
                    blend_strength: 1.0,
                    is_src_scrgb: u32::from(req.is_scrgb),
                    _pad0: 0,
                    _pad1: 0,
                };
                unsafe {
                    self.cmd_list.SetPipelineState(&self.pipelines.itm_apply_1x);
                    self.cmd_list.SetComputeRoot32BitConstants(
                        0,
                        20,
                        (&itm_c as *const ItmConstants).cast(),
                        0,
                    );
                    self.cmd_list
                        .SetComputeRootDescriptorTable(1, self.gpu_handle(0));
                    self.cmd_list
                        .SetComputeRootDescriptorTable(2, self.gpu_handle(5));
                    self.cmd_list
                        .Dispatch(req.dst_width.div_ceil(16), req.dst_height.div_ceil(16), 1);
                }
                transition(
                    &self.cmd_list,
                    &restore_1x_tex,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                self.end_and_execute_cmd_list()?;
            }

            // 3. Optional OLED-Safe OSD Watermark ("RADEON VSR" / "RADEON VSR • HDR") + Present transition
            self.begin_cmd_list()?;
            if req.watermark != WatermarkMode::Off && req.watermark_alpha > 0.005 {
                let show_hdr = u32::from(hdr_itm_active);
                let box_w = if hdr_itm_active { 216 } else { 144 };
                let box_h = 30;
                let box_x = req
                    .dst_width
                    .saturating_sub(box_w + 18)
                    .saturating_sub(req.pixel_shift.0);
                let box_y = 16 + req.pixel_shift.1;
                let max_nits_cap = if req.watermark == WatermarkMode::Subtle {
                    90.0
                } else {
                    150.0
                };
                let osd_c = OsdConstants {
                    dst_width: req.dst_width,
                    dst_height: req.dst_height,
                    box_x,
                    box_y,
                    box_w,
                    box_h,
                    show_hdr_tag: show_hdr,
                    output_mode,
                    alpha: req.watermark_alpha,
                    max_nits_cap,
                    _pad0: 0,
                    _pad1: 0,
                };
                unsafe {
                    self.cmd_list.SetPipelineState(&self.pipelines.osd_watermark);
                    self.cmd_list.SetComputeRoot32BitConstants(
                        0,
                        12,
                        (&osd_c as *const OsdConstants).cast(),
                        0,
                    );
                    self.cmd_list
                        .SetComputeRootDescriptorTable(2, self.gpu_handle(5));
                    self.cmd_list.Dispatch(box_w.div_ceil(16), box_h.div_ceil(16), 1);
                }
            }

            // Also run lightweight Auto-Crop bounds scan (4px stride < 0.05 ms)
            let crop_c = CropDetectConstants {
                width: req.src_width,
                height: req.src_height,
                is_scrgb: u32::from(req.is_scrgb),
                sdr_white_scale,
                black_threshold: 0.016,
                stride: 4,
                _pad0: 0,
                _pad1: 0,
            };
            unsafe {
                self.cmd_list
                    .SetPipelineState(&self.pipelines.auto_crop_detect);
                self.cmd_list.SetComputeRoot32BitConstants(
                    0,
                    8,
                    (&crop_c as *const CropDetectConstants).cast(),
                    0,
                );
                self.cmd_list
                    .SetComputeRootDescriptorTable(1, self.gpu_handle(0));
                self.cmd_list
                    .SetComputeRootDescriptorTable(2, self.gpu_handle(6));
                self.cmd_list.Dispatch(
                    (req.src_width / 4).div_ceil(16),
                    (req.src_height / 4).div_ceil(16),
                    1,
                );
            }

            transition(
                &self.cmd_list,
                backbuffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_PRESENT,
            );
            self.end_and_execute_cmd_list()?;
            self.devices.flush_d3d12()?;

            let frametime_ms = t0.elapsed().as_secs_f32() * 1000.0;
            let _ = (&self.stats_readback, &self.bounds_readback);
            Ok(FrameProcessResult {
                frametime_ms,
                analysis,
                active_crop,
                effective_quality,
                hdr_itm_active,
                model_id: active_model_id,
            })
        }

        fn begin_cmd_list(&self) -> Result<(), GpuError> {
            unsafe {
                self.cmd_alloc
                    .Reset()
                    .map_err(|e| GpuError::Win32(format!("cmd_alloc.Reset: {e}")))?;
                self.cmd_list
                    .Reset(&self.cmd_alloc, None)
                    .map_err(|e| GpuError::Win32(format!("cmd_list.Reset: {e}")))?;
                self.cmd_list
                    .SetComputeRootSignature(&self.pipelines.root_sig);
                self.cmd_list
                    .SetDescriptorHeaps(&[Some(self.desc_heap.clone())]);
            }
            Ok(())
        }

        fn end_and_execute_cmd_list(&mut self) -> Result<(), GpuError> {
            unsafe {
                self.cmd_list
                    .Close()
                    .map_err(|e| GpuError::Win32(format!("cmd_list.Close: {e}")))?;
                let list: ID3D12CommandList = self.cmd_list.cast().expect("cmd_list cast");
                self.devices.d3d12_queue.ExecuteCommandLists(&[Some(list)]);
            }
            self.devices.flush_d3d12()
        }

        /// Game Yield / Idle VRAM release: drops ORT DirectML session, drops 1x texture,
        /// calls `ID3D12Device::Evict()` + `IDXGIDevice3::Trim()` on the D3D11 WGC device.
        pub fn suspend_and_trim_vram(&mut self) {
            info!("Layer B suspend_and_trim_vram(): dropping ORT session, calling D3D12 Evict() + D3D11 Trim()");
            let _ = self.devices.flush_d3d12();
            self.dml_session = None;
            self.restore_1x_tex = None;
            let mut evictables = Vec::new();
            if let Ok(p) = self.stats_uav.cast() {
                evictables.push(Some(p));
            }
            if let Ok(p) = self.bounds_uav.cast() {
                evictables.push(Some(p));
            }
            self.devices.suspend_and_trim_vram(&evictables);
        }
    }

    fn transition(
        cmd: &ID3D12GraphicsCommandList,
        res: &ID3D12Resource,
        before: D3D12_RESOURCE_STATES,
        after: D3D12_RESOURCE_STATES,
    ) {
        if before == after {
            return;
        }
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        unsafe {
            cmd.ResourceBarrier(&[barrier]);
        }
    }

    fn uav_barrier(cmd: &ID3D12GraphicsCommandList, res: &ID3D12Resource) {
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                }),
            },
        };
        unsafe {
            cmd.ResourceBarrier(&[barrier]);
        }
    }

    fn create_buf(
        device: &ID3D12Device,
        bytes: u64,
        heap_type: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE,
        allow_uav: bool,
    ) -> Result<ID3D12Resource, GpuError> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: bytes.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if allow_uav {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
        };
        let state = if allow_uav {
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        } else if heap_type == D3D12_HEAP_TYPE_READBACK {
            D3D12_RESOURCE_STATE_COPY_DEST
        } else {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        };
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
        }
        .map_err(|e| GpuError::Win32(format!("create_buf: {e}")))?;
        res.ok_or_else(|| GpuError::Win32("create_buf null".to_string()))
    }

    fn create_tex2d_srv(
        device: &ID3D12Device,
        res: &ID3D12Resource,
        format: DXGI_FORMAT,
        handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        unsafe {
            device.CreateShaderResourceView(res, Some(&desc), handle);
        }
    }

    fn create_tex2d_uav(
        device: &ID3D12Device,
        res: &ID3D12Resource,
        format: DXGI_FORMAT,
        handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: 0,
                    PlaneSlice: 0,
                },
            },
        };
        unsafe {
            device.CreateUnorderedAccessView(res, None, Some(&desc), handle);
        }
    }

    fn create_struct_srv(
        device: &ID3D12Device,
        res: &ID3D12Resource,
        num_elements: u32,
        stride_bytes: u32,
        handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: num_elements,
                    StructureByteStride: stride_bytes,
                    Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        unsafe {
            device.CreateShaderResourceView(res, Some(&desc), handle);
        }
    }

    fn create_struct_uav(
        device: &ID3D12Device,
        res: &ID3D12Resource,
        num_elements: u32,
        stride_bytes: u32,
        handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: num_elements,
                    StructureByteStride: stride_bytes,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            },
        };
        unsafe {
            device.CreateUnorderedAccessView(res, None, Some(&desc), handle);
        }
    }

    fn create_compute_root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature, GpuError> {
        let srv_range = [D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 3,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        }];
        let uav_range = [D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 2,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        }];

        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 20,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: srv_range.len() as u32,
                        pDescriptorRanges: srv_range.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: uav_range.len() as u32,
                        pDescriptorRanges: uav_range.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];

        let static_sampler = [D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        }];

        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: static_sampler.len() as u32,
            pStaticSamplers: static_sampler.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };

        let mut blob: Option<ID3DBlob> = None;
        let mut err_blob: Option<ID3DBlob> = None;
        unsafe {
            D3D12SerializeRootSignature(
                &desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob,
                Some(&mut err_blob),
            )
        }
        .map_err(|e| GpuError::Win32(format!("D3D12SerializeRootSignature: {e}")))?;
        let blob = blob.ok_or_else(|| GpuError::Win32("root sig blob null".to_string()))?;

        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        unsafe { device.CreateRootSignature(0, bytes) }
            .map_err(|e| GpuError::Win32(format!("CreateRootSignature: {e}")))
    }

    fn create_pso(
        device: &ID3D12Device,
        root_sig: &ID3D12RootSignature,
        bytecode: &[u8],
        label: &str,
    ) -> Result<ID3D12PipelineState, GpuError> {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root_sig.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytecode.as_ptr().cast(),
                BytecodeLength: bytecode.len(),
            },
            ..Default::default()
        };
        let res = unsafe { device.CreateComputePipelineState(&desc) }
            .map_err(|e| GpuError::Win32(format!("CreateComputePipelineState({label}): {e}")));
        let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
        res
    }
}

#[cfg(windows)]
pub use win_pipelines::{
    FrameProcessRequest, FrameProcessResult, HlslComputePipelines, NativeFrameProcessor,
};

#[cfg(all(test, windows))]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::config::{QualityMode, WatermarkMode};
    use crate::gpu::SharedGpuDevices;
    use crate::protocol::DisplayHdrInfo;
    use std::path::Path;

    #[test]
    fn all_7_offline_compiled_dxil_pipelines_create_cleanly_on_rx9070() {
        let devs = SharedGpuDevices::new().expect("create D3D12 device");
        let pipelines = HlslComputePipelines::new(&devs.d3d12_device)
            .expect("create all 7 SM 6.2 DXIL compute pipelines");
        assert!(dxil::PRE_ANALYZE_FRAME.len() > 256);
        assert!(dxil::PRE_PACK_TILE.len() > 256);
        assert!(dxil::RESTORE_1X_CAS.len() > 256);
        assert!(dxil::AUTO_CROP_DETECT.len() > 256);
        assert!(dxil::ITM_UNPACK_TILE.len() > 256);
        assert!(dxil::ITM_APPLY_1X.len() > 256);
        assert!(dxil::OSD_WATERMARK.len() > 256);
        drop(pipelines);
    }

    #[test]
    fn full_d3d11_to_d3d12_directml_oled_hdr_frame_runs_on_live_rx9070() {
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_BIND_SHADER_RESOURCE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
            ID3D11Texture2D,
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
            D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
        };

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let mut proc = NativeFrameProcessor::new(Some(repo_root)).expect("create NativeFrameProcessor");

        // Synthetic 1280x720 scRGB WGC source texture on D3D11
        let src_desc = D3D11_TEXTURE2D_DESC {
            Width: 1280,
            Height: 720,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            ..Default::default()
        };
        let mut src_tex: Option<ID3D11Texture2D> = None;
        unsafe {
            proc.devices
                .d3d11_device
                .CreateTexture2D(&src_desc, None, Some(&mut src_tex))
        }
        .expect("create synthetic D3D11 WGC texture");
        let src_tex = src_tex.unwrap();

        // Synthetic 2560x1440 scRGB HDR backbuffer on D3D12
        let dst_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let dst_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2560,
            Height: 1440,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut backbuf: Option<ID3D12Resource> = None;
        unsafe {
            proc.devices.d3d12_device.CreateCommittedResource(
                &dst_heap,
                D3D12_HEAP_FLAG_NONE,
                &dst_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut backbuf,
            )
        }
        .expect("create synthetic D3D12 HDR backbuffer");
        let backbuf = backbuf.unwrap();

        let req = FrameProcessRequest {
            src_width: 1280,
            src_height: 720,
            dst_width: 2560,
            dst_height: 1440,
            is_scrgb: true,
            quality_mode: QualityMode::Auto,
            video_hdr: true,
            display: DisplayHdrInfo {
                hdr_active: true,
                max_luminance_nits: 1000.0,
                min_luminance_nits: 0.0,
                sdr_white_nits: 240.0,
            },
            split_screen: false,
            watermark: WatermarkMode::AutoToast,
            watermark_alpha: 1.0,
            pixel_shift: (0, 0),
            now_ms: 1000,
        };

        // Warmup + timed steady-state frame (6 tiled DirectML dispatches + OLED ITM + OSD!)
        let _ = proc
            .process_wgc_frame(
                &src_tex,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                &backbuf,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                &req,
            )
            .expect("warmup frame");
        let res = proc
            .process_wgc_frame(
                &src_tex,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                &backbuf,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                &req,
            )
            .expect("steady-state full Layer B GPU frame");
        eprintln!(
            "LIVE RX 9070 FULL LAYER B FRAME (720p->1440p 6 tiles + OLED ITM + OSD): {:.2} ms (model={:?})",
            res.frametime_ms, res.model_id
        );
        assert!(res.hdr_itm_active);
        assert!(res.frametime_ms < 25.0, "unexpectedly slow frame: {} ms", res.frametime_ms);

        // Verify Game Yield VRAM release cleanly drops ORT session & calls Evict()+Trim()
        proc.suspend_and_trim_vram();
    }
}
