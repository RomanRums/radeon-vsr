// Mirrors radeon-vsr-core::protocol (serde tag = "type", snake_case).

export type QualityMode = 'auto' | 'q1' | 'q2' | 'q3' | 'q4';
export type WatermarkMode = 'auto_toast' | 'subtle' | 'off';
export type EffectiveQuality = 'bypass' | 'enhance1x' | 'q1' | 'q2' | 'q3' | 'q4';
export type RadeonGeneration = 'non_amd' | 'other_amd' | 'rdna2' | 'rdna3' | 'rdna4';
export type GpuPerfTier = 'entry' | 'mainstream' | 'performance' | 'flagship';

export interface GpuProfileInfo {
  adapter_name: string;
  vendor_id: number;
  device_id: number;
  vram_mb: number;
  generation: RadeonGeneration;
  tier: GpuPerfTier;
  has_wmma: boolean;
  low_vram_mode: boolean;
  prefer_artcnn_directml_60fps: boolean;
  supported_rx_series: boolean;
}

export interface DisplayHdrInfo {
  hdr_active: boolean;
  max_luminance_nits: number;
  min_luminance_nits: number;
  sdr_white_nits: number;
}

export type DaemonToExtension =
  | {
      type: 'state_sync';
      enabled: boolean;
      quality: QualityMode;
      effective_quality: EffectiveQuality;
      video_hdr: boolean;
      watermark: WatermarkMode;
      suspended: boolean;
      suspend_reason: string | null;
      split_screen: boolean;
      display: DisplayHdrInfo;
      gpu?: GpuProfileInfo;
    }
  | { type: 'suspend'; reason: string }
  | { type: 'resume' }
  | { type: 'toggle_split_screen'; enabled: boolean }
  | { type: 'pong'; timestamp_ms: number };

export interface VideoStatusPayload {
  active: boolean;
  processing: boolean;
  width: number;
  height: number;
  fps: number;
  is_native_hdr: boolean;
  is_drm: boolean;
  effective_quality: EffectiveQuality;
  hdr_itm_active: boolean;
  frametime_ms: number;
  model_id: string | null;
}

export type ExtensionToDaemon =
  | { type: 'hello'; browser: string; extension_version: string; tab_id: number | null }
  | ({ type: 'video_status' } & VideoStatusPayload)
  | { type: 'ping'; timestamp_ms: number };

/** State the background service worker distributes to every content script. */
export interface ContentState {
  enabled: boolean;
  quality: QualityMode;
  video_hdr: boolean;
  watermark: WatermarkMode;
  suspended: boolean;
  split_screen: boolean;
  display: DisplayHdrInfo | null;
  gpu: GpuProfileInfo | null;
  daemon_connected: boolean;
}

export type BgToContent = { kind: 'state'; state: ContentState };
export type ContentToBg = { kind: 'video_status'; status: VideoStatusPayload };

export const CONTENT_PORT_NAME = 'rvsr-content';

export function defaultContentState(): ContentState {
  return {
    enabled: true,
    quality: 'auto',
    video_hdr: true,
    watermark: 'auto_toast',
    suspended: false,
    split_screen: false,
    display: null,
    gpu: null,
    daemon_connected: false,
  };
}

/**
 * Restores persisted MV3 session state after Service Worker sleep.
 * CRITICAL: Never restores stale `suspended: true` or `split_screen: true` from a previous
 * Game Yield session so newly opened videos after exiting a game always resume cleanly.
 */
export function restoreSessionState(stored: Partial<ContentState> | undefined | null): ContentState {
  return {
    ...defaultContentState(),
    ...(stored ?? {}),
    suspended: false,
    split_screen: false,
    daemon_connected: false,
  };
}

/**
 * Returns true ONLY for genuine DRM/CORS SecurityError exceptions on WebGPU importExternalTexture.
 * Non-security GPU errors (InvalidStateError, OperationError, lost GPUDevice after fullscreen games)
 * must trigger a clean WebGPU re-attach, NEVER a permanent DRM blacklist of the <video> element!
 */
export function isDrmSecurityError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const name = (err as { name?: unknown }).name;
  return name === 'SecurityError';
}

export function inactiveStatus(): VideoStatusPayload {
  return {
    active: false,
    processing: false,
    width: 0,
    height: 0,
    fps: 0,
    is_native_hdr: false,
    is_drm: false,
    effective_quality: 'bypass',
    hdr_itm_active: false,
    frametime_ms: 0,
    model_id: null,
  };
}
