// Radeon VSR MV3 background service worker.
// One lazy Native Messaging connection per browser, fan-out of daemon state to all content scripts,
// aggregation of per-tab video status back to the daemon. Zero network access, zero ports.

import {
  CONTENT_PORT_NAME,
  defaultContentState,
  inactiveStatus,
  restoreSessionState,
  type BgToContent,
  type ContentState,
  type ContentToBg,
  type DaemonToExtension,
  type ExtensionToDaemon,
  type VideoStatusPayload,
} from './protocol';

const NATIVE_HOST = 'com.radeon_vsr.host';
const MAX_BACKOFF_MS = 60_000;
const IDLE_DISCONNECT_MS = 10_000;
const STATUS_THROTTLE_MS = 1_000;

let state: ContentState = defaultContentState();
let nativePort: chrome.runtime.Port | null = null;
let backoffMs = 1_000;
let reconnectTimer: ReturnType<typeof setTimeout> | undefined;
let idleTimer: ReturnType<typeof setTimeout> | undefined;
let statusTimer: ReturnType<typeof setTimeout> | undefined;
let lastSentStatus: VideoStatusPayload | null = null;
let lastSentAt = 0;
let nextPortId = 1;

const contentPorts = new Map<number, chrome.runtime.Port>();
const statuses = new Map<number, VideoStatusPayload>();

const stateRestored = chrome.storage.session
  .get('state')
  .then((r) => {
    if (r.state) state = restoreSessionState(r.state as Partial<ContentState>);
  })
  .catch(() => undefined);

function persistState(): void {
  void chrome.storage.session.set({ state }).catch(() => undefined);
}

function broadcastState(): void {
  const msg: BgToContent = { kind: 'state', state };
  for (const port of contentPorts.values()) {
    try {
      port.postMessage(msg);
    } catch {
      /* port closed */
    }
  }
  persistState();
}

function browserName(): string {
  const brands = (navigator as Navigator & { userAgentData?: { brands: { brand: string }[] } }).userAgentData
    ?.brands.map((b) => b.brand) ?? [];
  if ((navigator as Navigator & { brave?: unknown }).brave) return 'brave';
  if (brands.some((b) => b.includes('Edge'))) return 'edge';
  return 'chrome';
}

function sendNative(msg: ExtensionToDaemon): void {
  try {
    nativePort?.postMessage(msg);
  } catch {
    /* disconnected */
  }
}

function handleDaemonMessage(msg: DaemonToExtension): void {
  switch (msg.type) {
    case 'state_sync':
      state = {
        enabled: msg.enabled,
        quality: msg.quality,
        video_hdr: msg.video_hdr,
        watermark: msg.watermark,
        suspended: msg.suspended,
        split_screen: msg.split_screen,
        display: msg.display,
        gpu: msg.gpu ?? state.gpu,
        daemon_connected: true,
      };
      backoffMs = 1_000;
      break;
    case 'suspend':
      state = { ...state, suspended: true };
      break;
    case 'resume':
      state = { ...state, suspended: false };
      break;
    case 'toggle_split_screen':
      state = { ...state, split_screen: msg.enabled };
      break;
    case 'pong':
      return;
  }
  broadcastState();
}

function scheduleReconnect(): void {
  if (reconnectTimer !== undefined || contentPorts.size === 0) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = undefined;
    ensureNative();
  }, backoffMs);
  backoffMs = Math.min(backoffMs * 2, MAX_BACKOFF_MS);
}

function ensureNative(): void {
  if (nativePort || contentPorts.size === 0) return;
  let port: chrome.runtime.Port;
  try {
    port = chrome.runtime.connectNative(NATIVE_HOST);
  } catch {
    scheduleReconnect();
    return;
  }
  nativePort = port;
  port.onMessage.addListener((m: DaemonToExtension) => handleDaemonMessage(m));
  port.onDisconnect.addListener(() => {
    void chrome.runtime.lastError; // daemon absent / host not registered: standalone mode
    if (nativePort === port) nativePort = null;
    lastSentStatus = null;
    if (state.daemon_connected || state.suspended) {
      // Never leave tabs stuck in Game Yield when the daemon disappears.
      state = { ...state, daemon_connected: false, suspended: false, split_screen: false };
      broadcastState();
    }
    scheduleReconnect();
  });
  sendNative({
    type: 'hello',
    browser: browserName(),
    extension_version: chrome.runtime.getManifest().version,
    tab_id: null,
  });
  pushAggregate(true);
}

function aggregateStatus(): VideoStatusPayload {
  let best: VideoStatusPayload | null = null;
  for (const s of statuses.values()) {
    if (s.processing) return s;
    if (s.active && !best) best = s;
  }
  return best ?? inactiveStatus();
}

function pushAggregate(force = false): void {
  if (!nativePort) return;
  const agg = aggregateStatus();
  const stateChanged =
    !lastSentStatus ||
    lastSentStatus.active !== agg.active ||
    lastSentStatus.processing !== agg.processing ||
    lastSentStatus.effective_quality !== agg.effective_quality ||
    lastSentStatus.hdr_itm_active !== agg.hdr_itm_active;
  const now = Date.now();
  if (force || stateChanged || now - lastSentAt >= STATUS_THROTTLE_MS) {
    clearTimeout(statusTimer);
    statusTimer = undefined;
    sendNative({ type: 'video_status', ...agg });
    lastSentStatus = agg;
    lastSentAt = now;
  } else if (statusTimer === undefined) {
    statusTimer = setTimeout(() => {
      statusTimer = undefined;
      pushAggregate(true);
    }, STATUS_THROTTLE_MS - (now - lastSentAt));
  }
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== CONTENT_PORT_NAME) return;
  const id = nextPortId++;
  contentPorts.set(id, port);
  clearTimeout(idleTimer);
  idleTimer = undefined;

  void stateRestored.then(() => {
    try {
      port.postMessage({ kind: 'state', state } satisfies BgToContent);
    } catch {
      /* closed */
    }
    if (nativePort && (state.suspended || !state.daemon_connected)) {
      // Force fresh authoritative StateSync from daemon when a new tab attaches after Game Yield
      sendNative({
        type: 'hello',
        browser: browserName(),
        extension_version: chrome.runtime.getManifest().version,
        tab_id: null,
      });
    } else {
      ensureNative();
    }
  });

  port.onMessage.addListener((msg: ContentToBg) => {
    if (msg?.kind === 'video_status') {
      statuses.set(id, msg.status);
      pushAggregate();
    }
  });

  port.onDisconnect.addListener(() => {
    void chrome.runtime.lastError;
    contentPorts.delete(id);
    statuses.delete(id);
    pushAggregate(true);
    if (contentPorts.size === 0) {
      clearTimeout(reconnectTimer);
      reconnectTimer = undefined;
      idleTimer = setTimeout(() => {
        if (contentPorts.size === 0 && nativePort) {
          nativePort.disconnect();
          nativePort = null;
          lastSentStatus = null;
          // Clear transient Game Yield state on intentional idle disconnect (onDisconnect won't fire!)
          state = { ...state, daemon_connected: false, suspended: false, split_screen: false };
          persistState();
        }
      }, IDLE_DISCONNECT_MS);
    }
  });
});
