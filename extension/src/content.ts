// Radeon VSR MV3 content script.
// Enforces:
//  - 1 shared GPUDevice per document, max 1 active <video> (>= 360px, visible, !PiP, !fullscreen-video)
//  - VideoFrame(video).colorSpace?.transfer HDR probe -> complete bypass on native PQ/HLG
//  - DRM/CORS protection (mediaKeys + encrypted event + try/catch on importExternalTexture)
//  - requestVideoFrameCallback cadence (24/30/60fps), anti-oscillation 3-window > 13.5ms step-down
//  - OLED-safe Shadow DOM watermark (lit ONLY while actively processing frames)

import {
  CONTENT_PORT_NAME,
  defaultContentState,
  inactiveStatus,
  isDrmSecurityError,
  type BgToContent,
  type ContentState,
  type ContentToBg,
  type VideoStatusPayload,
} from './protocol';
import {
  FRAMETIME_BUDGET_MS,
  VsrRenderer,
  getGpuContext,
  onGpuDeviceLost,
  releaseGpuContext,
  selectTier,
  stepDownTier,
  type Tier,
} from './webgpu_pipeline';
import { OledWatermark } from './watermark';

const MIN_VIDEO_PX = 360;
const STATUS_REPORT_INTERVAL_MS = 500;
const WINDOW_SAMPLES = 15;
const OVER_BUDGET_WINDOWS = 3;

let state: ContentState = defaultContentState();
let port: chrome.runtime.Port | null = null;
let portReconnectTimer: number | undefined;

// Per-video metadata tracked weakly so removed DOM nodes are GC'd cleanly (zero leaks on X/Reddit feeds)
const drmVideos = new WeakSet<HTMLVideoElement>();
const hdrCache = new WeakMap<HTMLVideoElement, { key: string; isNativeHdr: boolean }>();
const observedVideos = new Set<HTMLVideoElement>();
const visibleRatios = new WeakMap<HTMLVideoElement, number>();

interface ActiveSession {
  video: HTMLVideoElement;
  canvas: HTMLCanvasElement;
  watermark: OledWatermark;
  renderer: VsrRenderer;
  resizeObs: ResizeObserver;
  rvfcHandle: number | null;
  lastMediaTime: number;
  lastPresented: number;
  fps: number;
  streamKey: string;
  ceiling: Tier | null;
  emaMs: number;
  windowAccumMs: number;
  windowCount: number;
  overBudgetWindows: number;
  preparing: boolean;
  renderedFirstFrame: boolean;
  lastStatusSentAt: number;
  uvRect: [number, number, number, number];
}

let active: ActiveSession | null = null;
let attachingVideo: HTMLVideoElement | null = null;
let evalScheduled = false;
let gpuRetryCount = 0;
let gpuRetryTimer: number | undefined;
const MAX_GPU_RETRIES = 6;
const GPU_RETRY_DELAY_MS = 800;

function clearGpuRetry(): void {
  if (gpuRetryTimer !== undefined) {
    window.clearTimeout(gpuRetryTimer);
    gpuRetryTimer = undefined;
  }
}

function scheduleGpuRetry(): void {
  if (gpuRetryTimer !== undefined || gpuRetryCount >= MAX_GPU_RETRIES) return;
  gpuRetryCount += 1;
  gpuRetryTimer = window.setTimeout(() => {
    gpuRetryTimer = undefined;
    scheduleEvaluate();
  }, GPU_RETRY_DELAY_MS * gpuRetryCount);
}

// Recover cleanly whenever Chromium resets the WebGPU device (e.g., exiting fullscreen DX12 games!)
onGpuDeviceLost(() => {
  if (active) teardownActive(false);
  attachingVideo = null;
  if (state.enabled && !state.suspended && !document.hidden) {
    scheduleGpuRetry();
  }
});

// ---------------------------------------------------------------------------
// Background port (lazy reconnect if MV3 service worker restarts)
// ---------------------------------------------------------------------------
function connectPort(): void {
  if (port) return;
  try {
    const p = chrome.runtime.connect({ name: CONTENT_PORT_NAME });
    port = p;
    p.onMessage.addListener((msg: BgToContent) => {
      if (msg?.kind !== 'state') return;
      const wasSuspended = state.suspended;
      const prevQuality = state.quality;
      state = msg.state;
      if (active && prevQuality !== state.quality) {
        active.ceiling = null;
        active.overBudgetWindows = 0;
      }
      if (!wasSuspended && state.suspended) {
        // Game Yield: immediately release canvas + GPUDevice VRAM back to the game
        clearGpuRetry();
        attachingVideo = null;
        teardownActive(true);
        void releaseGpuContext();
        return;
      }
      if (wasSuspended && !state.suspended) {
        // Exiting Game Yield: reset retry budget so post-game video re-attaches reliably
        gpuRetryCount = 0;
        clearGpuRetry();
      }
      if (!state.enabled) {
        clearGpuRetry();
        attachingVideo = null;
        teardownActive(true);
        return;
      }
      scheduleEvaluate();
      if (active && active.renderedFirstFrame) {
        updateWatermarkUi(active);
      }
    });
    p.onDisconnect.addListener(() => {
      void chrome.runtime.lastError;
      if (port === p) port = null;
      if (observedVideos.size > 0 && portReconnectTimer === undefined) {
        portReconnectTimer = window.setTimeout(() => {
          portReconnectTimer = undefined;
          if (observedVideos.size > 0) connectPort();
        }, 2000);
      }
    });
  } catch {
    // Extension context invalidated on reload; gracefully go inert
  }
}

function sendStatus(payload: VideoStatusPayload): void {
  if (!port) return;
  try {
    port.postMessage({ kind: 'video_status', status: payload } satisfies ContentToBg);
  } catch {
    /* disconnected */
  }
}

// ---------------------------------------------------------------------------
// Native HDR probe via WebCodecs VideoFrame (mandatory Chromium HDR invariant)
// ---------------------------------------------------------------------------
function probeNativeHdr(video: HTMLVideoElement): boolean {
  const key = `${video.videoWidth}x${video.videoHeight}:${video.currentSrc}`;
  const cached = hdrCache.get(video);
  if (cached && cached.key === key) return cached.isNativeHdr;

  let isNativeHdr = false;
  if (typeof VideoFrame === 'function' && video.readyState >= 2 && video.videoWidth > 0) {
    let vf: VideoFrame | null = null;
    try {
      vf = new VideoFrame(video);
      const t = vf.colorSpace?.transfer as string | null | undefined;
      isNativeHdr = t === 'pq' || t === 'smpte2084' || t === 'hlg' || t === 'arib-std-b67';
    } catch {
      // SecurityError on cross-origin or DRM video -> mark DRM so we bypass cleanly
      drmVideos.add(video);
      return false;
    } finally {
      try {
        vf?.close();
      } catch {
        /* already closed */
      }
    }
  }
  hdrCache.set(video, { key, isNativeHdr });
  return isNativeHdr;
}

function isDrmOrProtected(video: HTMLVideoElement): boolean {
  if (drmVideos.has(video)) return true;
  if (video.mediaKeys != null) {
    drmVideos.add(video);
    return true;
  }
  return false;
}

function isEligibleVideo(video: HTMLVideoElement): { ok: boolean; area: number; rect: DOMRect } {
  const empty = new DOMRect();
  if (!video.isConnected || document.hidden) return { ok: false, area: 0, rect: empty };
  if (video.paused || video.ended || video.readyState < 2) return { ok: false, area: 0, rect: empty };
  if (document.pictureInPictureElement === video) return { ok: false, area: 0, rect: empty };
  // Top-layer fullscreen <video> itself hides sibling <canvas> -> must bypass cleanly
  if (document.fullscreenElement === video) return { ok: false, area: 0, rect: empty };
  if (isDrmOrProtected(video)) return { ok: false, area: 0, rect: empty };

  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (vw < MIN_VIDEO_PX && vh < MIN_VIDEO_PX) return { ok: false, area: 0, rect: empty };

  const rect = video.getBoundingClientRect();
  if (rect.width < MIN_VIDEO_PX && rect.height < MIN_VIDEO_PX) return { ok: false, area: 0, rect: empty };
  const ratio = visibleRatios.get(video) ?? 1;
  if (ratio < 0.25) return { ok: false, area: 0, rect: empty };

  // Probe native HDR -> complete bypass so 10-bit PQ/HLG MPO is never clipped to SDR!
  if (probeNativeHdr(video)) {
    return { ok: false, area: 0, rect: empty };
  }

  return { ok: true, area: rect.width * rect.height, rect };
}

// ---------------------------------------------------------------------------
// Canvas geometry matching (<video> object-fit contain / cover / fill)
// ---------------------------------------------------------------------------
function computeContentBox(video: HTMLVideoElement): {
  left: number;
  top: number;
  width: number;
  height: number;
  uvRect: [number, number, number, number];
} {
  const style = window.getComputedStyle(video);
  const fit = style.objectFit || 'contain';
  const elW = video.clientWidth || video.getBoundingClientRect().width;
  const elH = video.clientHeight || video.getBoundingClientRect().height;
  const vw = Math.max(1, video.videoWidth);
  const vh = Math.max(1, video.videoHeight);
  const baseLeft = video.offsetLeft;
  const baseTop = video.offsetTop;

  if (fit === 'fill' || elW <= 0 || elH <= 0) {
    return { left: baseLeft, top: baseTop, width: elW, height: elH, uvRect: [0, 0, 1, 1] };
  }

  const videoAspect = vw / vh;
  const boxAspect = elW / elH;

  if (fit === 'cover') {
    if (videoAspect > boxAspect) {
      const scaleX = boxAspect / videoAspect;
      return {
        left: baseLeft,
        top: baseTop,
        width: elW,
        height: elH,
        uvRect: [(1 - scaleX) * 0.5, 0, scaleX, 1],
      };
    } else {
      const scaleY = videoAspect / boxAspect;
      return {
        left: baseLeft,
        top: baseTop,
        width: elW,
        height: elH,
        uvRect: [0, (1 - scaleY) * 0.5, 1, scaleY],
      };
    }
  }

  // Default: 'contain' / 'scale-down' — size canvas strictly to rendered video rect (no letterbox occlusion)
  if (videoAspect > boxAspect) {
    const drawH = elW / videoAspect;
    return {
      left: baseLeft,
      top: baseTop + (elH - drawH) * 0.5,
      width: elW,
      height: drawH,
      uvRect: [0, 0, 1, 1],
    };
  } else {
    const drawW = elH * videoAspect;
    return {
      left: baseLeft + (elW - drawW) * 0.5,
      top: baseTop,
      width: drawW,
      height: elH,
      uvRect: [0, 0, 1, 1],
    };
  }
}

function syncCanvasLayout(session: ActiveSession): void {
  const { video, canvas, watermark } = session;
  const box = computeContentBox(video);
  session.uvRect = box.uvRect;

  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const targetW = Math.max(1, Math.round(box.width * dpr));
  const targetH = Math.max(1, Math.round(box.height * dpr));
  if (canvas.width !== targetW) canvas.width = targetW;
  if (canvas.height !== targetH) canvas.height = targetH;

  const cs = canvas.style;
  cs.left = `${box.left}px`;
  cs.top = `${box.top}px`;
  cs.width = `${box.width}px`;
  cs.height = `${box.height}px`;

  const videoZ = window.getComputedStyle(video).zIndex;
  const baseZ = Number.isFinite(Number(videoZ)) ? Number(videoZ) : 0;
  cs.zIndex = String(baseZ);
  watermark.place(box.left, box.top, box.width, box.height, String(baseZ + 1));
}

function isHdrItmEnabled(): boolean {
  if (!state.video_hdr) return false;
  if (state.display) return state.display.hdr_active;
  // Standalone fallback (before daemon connects): probe CSS dynamic-range media query
  return window.matchMedia?.('(dynamic-range: high)').matches ?? false;
}

function updateWatermarkUi(session: ActiveSession): void {
  const hdrOn = isHdrItmEnabled();
  const label = hdrOn ? 'RADEON VSR • HDR' : 'RADEON VSR';
  const tierLabel = session.renderer.tier.toUpperCase().replace('ENHANCE', '');
  const model = session.renderer.modelId ?? '1x HLSL';
  const ms = session.emaMs > 0 ? `${session.emaMs.toFixed(1)} ms` : '...';
  session.watermark.update(state.watermark, label, state.split_screen, `${tierLabel} • ${model} • ${ms}`);
}

// ---------------------------------------------------------------------------
// Attach / Teardown / rVFC frame pump
// ---------------------------------------------------------------------------
function teardownActive(notifyInactive: boolean): void {
  if (!active) return;
  const s = active;
  active = null;
  if (s.rvfcHandle !== null && typeof s.video.cancelVideoFrameCallback === 'function') {
    try {
      s.video.cancelVideoFrameCallback(s.rvfcHandle);
    } catch {
      /* ignore */
    }
  }
  s.resizeObs.disconnect();
  s.renderer.destroy();
  s.canvas.remove();
  s.watermark.destroy();
  if (notifyInactive) sendStatus(inactiveStatus());
}

async function attachVideo(video: HTMLVideoElement): Promise<void> {
  if (active?.video === video || attachingVideo === video) return;
  attachingVideo = video;
  teardownActive(false);

  const parent = video.parentElement;
  if (!parent) {
    attachingVideo = null;
    return;
  }

  let ctx: Awaited<ReturnType<typeof getGpuContext>> = null;
  try {
    ctx = await getGpuContext((file) => chrome.runtime.getURL(file));
  } finally {
    if (attachingVideo === video) attachingVideo = null;
  }
  if (!ctx || ctx.lost) {
    if (state.enabled && !state.suspended && !document.hidden) scheduleGpuRetry();
    return;
  }
  if (!state.enabled || state.suspended || !isEligibleVideo(video).ok) return;
  if (active) return; // another attach raced

  // Ensure parent can anchor absolute canvas without disrupting layout
  if (window.getComputedStyle(parent).position === 'static') {
    parent.style.position = 'relative';
  }

  const canvas = document.createElement('canvas');
  canvas.setAttribute('data-radeon-vsr-canvas', '');
  Object.assign(canvas.style, {
    position: 'absolute',
    pointerEvents: 'none',
    background: 'transparent',
    visibility: 'hidden', // stay hidden until first frame renders cleanly (zero black flash!)
  });

  const watermark = new OledWatermark();
  // Insert directly after <video> in its stacking context so HTML subtitles & player controls stay ABOVE!
  video.insertAdjacentElement('afterend', canvas);
  canvas.insertAdjacentElement('afterend', watermark.host);

  let renderer: VsrRenderer;
  try {
    renderer = new VsrRenderer(ctx, canvas);
  } catch {
    canvas.remove();
    watermark.destroy();
    return;
  }

  const session: ActiveSession = {
    video,
    canvas,
    watermark,
    renderer,
    resizeObs: new ResizeObserver(() => {
      if (active === session) syncCanvasLayout(session);
    }),
    rvfcHandle: null,
    lastMediaTime: -1,
    lastPresented: 0,
    fps: 30,
    streamKey: '',
    ceiling: null,
    emaMs: 0,
    windowAccumMs: 0,
    windowCount: 0,
    overBudgetWindows: 0,
    preparing: false,
    renderedFirstFrame: false,
    lastStatusSentAt: 0,
    uvRect: [0, 0, 1, 1],
  };

  session.resizeObs.observe(video);
  syncCanvasLayout(session);
  active = session;

  scheduleNextFrame(session);
}

function scheduleNextFrame(session: ActiveSession): void {
  if (active !== session) return;
  if (typeof session.video.requestVideoFrameCallback === 'function') {
    session.rvfcHandle = session.video.requestVideoFrameCallback((_now, meta) => {
      session.rvfcHandle = null;
      void onVideoFrame(session, meta);
    });
  }
}

async function onVideoFrame(
  session: ActiveSession,
  meta: VideoFrameCallbackMetadata,
): Promise<void> {
  if (active !== session) return;
  const { video, renderer } = session;

  // Re-verify all guardrails (tab hidden, PiP, fullscreen-video, DRM, native HDR)
  if (!state.enabled || state.suspended || !isEligibleVideo(video).ok) {
    const isHdr = probeNativeHdr(video);
    const isDrm = isDrmOrProtected(video);
    teardownActive(false);
    sendStatus({
      ...inactiveStatus(),
      active: !video.paused && !video.ended,
      width: video.videoWidth,
      height: video.videoHeight,
      fps: session.fps,
      is_native_hdr: isHdr,
      is_drm: isDrm,
    });
    return;
  }

  const srcW = video.videoWidth;
  const srcH = video.videoHeight;
  if (srcW < 2 || srcH < 2) {
    scheduleNextFrame(session);
    return;
  }

  // Estimate live video FPS from rVFC metadata
  if (session.lastMediaTime >= 0 && meta.mediaTime > session.lastMediaTime) {
    const dt = meta.mediaTime - session.lastMediaTime;
    const df = Math.max(1, meta.presentedFrames - session.lastPresented);
    const instFps = df / dt;
    if (instFps >= 10 && instFps <= 240) {
      session.fps = session.fps * 0.8 + instFps * 0.2;
    }
  }
  session.lastMediaTime = meta.mediaTime;
  session.lastPresented = meta.presentedFrames;

  // Detect ABR resolution switch -> reset anti-oscillation ceiling
  const key = `${srcW}x${srcH}`;
  if (session.streamKey !== key) {
    session.streamKey = key;
    session.ceiling = null;
    session.emaMs = 0;
    session.windowAccumMs = 0;
    session.windowCount = 0;
    session.overBudgetWindows = 0;
    syncCanvasLayout(session);
  }

  const outputScale = Math.max(session.canvas.width / srcW, session.canvas.height / srcH);
  const effectiveGpu = state.gpu ?? session.renderer.gpuProfile;
  const desiredTier = selectTier(
    state.quality,
    srcW,
    srcH,
    session.fps,
    outputScale,
    session.ceiling,
    effectiveGpu,
  );

  if (!renderer.isPreparedFor(srcW, srcH, desiredTier)) {
    if (!session.preparing) {
      session.preparing = true;
      void renderer
        .prepare(srcW, srcH, desiredTier)
        .catch(() => {
          if (active === session) teardownActive(true);
        })
        .finally(() => {
          session.preparing = false;
        });
    }
    scheduleNextFrame(session);
    return;
  }

  const hdrItm = isHdrItmEnabled();
  const maxNits = state.display?.max_luminance_nits ?? 1000;
  const sdrWhiteNits = state.display?.sdr_white_nits ?? 200;

  if (renderer.isDeviceLost) {
    teardownActive(false);
    scheduleGpuRetry();
    return;
  }

  let donePromise: Promise<number>;
  try {
    donePromise = renderer.render(video, {
      tier: desiredTier,
      hdrItm,
      maxNits,
      sdrWhiteNits,
      splitScreen: state.split_screen,
      uvRect: session.uvRect,
    });
  } catch (err) {
    if (isDrmSecurityError(err)) {
      // Genuine DRM / CORS SecurityError on importExternalTexture -> instant clean bypass!
      drmVideos.add(video);
      teardownActive(false);
      sendStatus({
        ...inactiveStatus(),
        active: true,
        width: srcW,
        height: srcH,
        fps: session.fps,
        is_drm: true,
      });
    } else {
      // Transient WebGPU device/context error (e.g. fullscreen game exit): recover & retry!
      teardownActive(false);
      void releaseGpuContext().then(() => {
        if (state.enabled && !state.suspended && !document.hidden) scheduleGpuRetry();
      });
    }
    return;
  }

  if (!session.renderedFirstFrame) {
    session.renderedFirstFrame = true;
    gpuRetryCount = 0;
    clearGpuRetry();
    session.canvas.style.visibility = 'visible';
    updateWatermarkUi(session);
  }

  // Schedule next rVFC immediately so GPU overlaps cleanly with decode
  scheduleNextFrame(session);

  try {
    const ms = await donePromise;
    if (active !== session) return;

    session.emaMs = session.emaMs <= 0 ? ms : session.emaMs * 0.75 + ms * 0.25;
    session.windowAccumMs += ms;
    session.windowCount += 1;

    // Anti-oscillation frametime budget check (> 13.5 ms for 3 consecutive windows -> step down & lock)
    if (session.windowCount >= WINDOW_SAMPLES) {
      const avg = session.windowAccumMs / session.windowCount;
      session.windowAccumMs = 0;
      session.windowCount = 0;
      if (state.quality === 'auto') {
        if (avg > FRAMETIME_BUDGET_MS) {
          session.overBudgetWindows += 1;
          if (session.overBudgetWindows >= OVER_BUDGET_WINDOWS) {
            session.overBudgetWindows = 0;
            const lower = stepDownTier(renderer.tier);
            if (lower) {
              session.ceiling = lower;
            }
          }
        } else {
          session.overBudgetWindows = 0;
        }
      }
    }

    const now = performance.now();
    if (now - session.lastStatusSentAt >= STATUS_REPORT_INTERVAL_MS) {
      session.lastStatusSentAt = now;
      if (state.split_screen) updateWatermarkUi(session);
      sendStatus({
        active: true,
        processing: true,
        width: srcW,
        height: srcH,
        fps: Math.round(session.fps),
        is_native_hdr: false,
        is_drm: false,
        effective_quality: renderer.tier,
        hdr_itm_active: hdrItm,
        frametime_ms: Number(session.emaMs.toFixed(2)),
        model_id: renderer.modelId,
      });
    }
  } catch {
    if (active === session && renderer.isDeviceLost) {
      teardownActive(false);
      if (state.enabled && !state.suspended && !document.hidden) scheduleGpuRetry();
    }
  }
}

// ---------------------------------------------------------------------------
// Video discovery (MutationObserver + IntersectionObserver, max 1 active video)
// ---------------------------------------------------------------------------
const intersectionObs = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      visibleRatios.set(e.target as HTMLVideoElement, e.intersectionRatio);
    }
    scheduleEvaluate();
  },
  { threshold: [0, 0.25, 0.5, 0.75, 1] },
);

function trackVideo(video: HTMLVideoElement): void {
  if (observedVideos.has(video)) return;
  observedVideos.add(video);
  connectPort();
  intersectionObs.observe(video);

  const onEncrypted = () => {
    drmVideos.add(video);
    if (active?.video === video) {
      teardownActive(false);
      sendStatus({ ...inactiveStatus(), active: true, is_drm: true });
    }
  };
  const onChange = () => {
    hdrCache.delete(video);
    scheduleEvaluate();
  };
  const onState = () => scheduleEvaluate();

  video.addEventListener('encrypted', onEncrypted);
  video.addEventListener('loadeddata', onChange);
  video.addEventListener('loadedmetadata', onChange);
  video.addEventListener('resize', onChange);
  video.addEventListener('play', onState);
  video.addEventListener('playing', onState);
  video.addEventListener('pause', onState);
  video.addEventListener('ended', onState);
  video.addEventListener('enterpictureinpicture', onState);
  video.addEventListener('leavepictureinpicture', onState);
}

function scanSubtree(root: ParentNode): void {
  if (root instanceof HTMLVideoElement) {
    trackVideo(root);
    return;
  }
  const vids = root.querySelectorAll?.('video');
  if (vids) {
    for (const v of vids) trackVideo(v);
  }
}

function scheduleEvaluate(): void {
  if (evalScheduled) return;
  evalScheduled = true;
  window.requestAnimationFrame(() => {
    evalScheduled = false;
    evaluateBestVideo();
  });
}

function evaluateBestVideo(): void {
  if (!state.enabled || state.suspended || document.hidden) {
    teardownActive(true);
    return;
  }

  let best: HTMLVideoElement | null = null;
  let bestArea = 0;

  for (const v of Array.from(observedVideos)) {
    if (!v.isConnected) {
      observedVideos.delete(v);
      intersectionObs.unobserve(v);
      continue;
    }
    const res = isEligibleVideo(v);
    if (res.ok && res.area > bestArea) {
      best = v;
      bestArea = res.area;
    }
  }

  if (!best) {
    teardownActive(true);
    return;
  }

  if (active?.video !== best) {
    void attachVideo(best);
  } else if (active) {
    syncCanvasLayout(active);
  }
}

// Observe dynamic SPAs (YouTube, Twitch, X, Reddit, embeds)
const mutObs = new MutationObserver((mutations) => {
  let touched = false;
  for (const m of mutations) {
    for (const node of m.addedNodes) {
      if (node instanceof Element) {
        scanSubtree(node);
        touched = true;
      }
    }
    for (const node of m.removedNodes) {
      if (active && (node === active.video || (node instanceof Element && node.contains(active.video)))) {
        teardownActive(true);
        touched = true;
      }
    }
  }
  if (touched) scheduleEvaluate();
});

mutObs.observe(document.documentElement, { childList: true, subtree: true });
document.addEventListener('visibilitychange', () => scheduleEvaluate());
document.addEventListener('fullscreenchange', () => scheduleEvaluate());
window.addEventListener('resize', () => {
  if (active) syncCanvasLayout(active);
});

// Fallback in-page Alt+Shift+V toggle when daemon isn't connected (standalone evaluation)
window.addEventListener('keydown', (e) => {
  if (!state.daemon_connected && e.altKey && e.shiftKey && e.code === 'KeyV') {
    state = { ...state, split_screen: !state.split_screen };
    if (active && active.renderedFirstFrame) updateWatermarkUi(active);
  }
});

scanSubtree(document);
scheduleEvaluate();
