import assert from 'node:assert/strict';
import { restoreSessionState, isDrmSecurityError } from '../dist-test/resume_helpers.js';

// 1. Restoring persisted MV3 session state after a game MUST clear stale suspended=true
{
  const restored = restoreSessionState({
    enabled: true,
    quality: 'auto',
    video_hdr: true,
    watermark: 'auto_toast',
    suspended: true,
    split_screen: true,
    display: { hdr_active: true, max_luminance_nits: 1000, min_luminance_nits: 0, sdr_white_nits: 240 },
    gpu: null,
    daemon_connected: true,
  });
  assert.equal(restored.suspended, false, 'stale suspended=true from storage.session must be cleared on SW wake');
  assert.equal(restored.daemon_connected, false, 'daemon_connected must reset to false until live StateSync');
  assert.equal(restored.split_screen, false, 'stale split_screen must reset on SW wake');
  assert.equal(restored.enabled, true, 'user enabled preference must be preserved');
}

// 2. Only genuine SecurityError counts as DRM/CORS; GPU device-lost / InvalidStateError must NOT ban <video>
{
  assert.equal(isDrmSecurityError(new DOMException('Cross-origin', 'SecurityError')), true);
  assert.equal(isDrmSecurityError(new DOMException('Device was lost', 'InvalidStateError')), false);
  assert.equal(isDrmSecurityError(new DOMException('GPU op failed', 'OperationError')), false);
  assert.equal(isDrmSecurityError(new Error('renderer not prepared')), false);
  assert.equal(isDrmSecurityError(null), false);
}

console.log('RESUME_RECOVERY_TESTS_OK');
