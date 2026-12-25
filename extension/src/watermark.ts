// OLED-safe Shadow DOM watermark ("RADEON VSR" / "RADEON VSR • HDR").
// Lights up ONLY while frames are actually being processed.

import type { WatermarkMode } from './protocol';

const TOAST_MS = 3500;
const PIXEL_SHIFT_PERIOD_MS = 3 * 60 * 1000;

const STYLE = `
:host { all: initial; position: absolute; pointer-events: none; z-index: 2147483000; contain: layout style; }
.badge {
  position: absolute; top: 14px; right: 16px;
  font: 600 12px/1 "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
  letter-spacing: 0.14em; color: #f4f4f5; white-space: nowrap;
  padding: 7px 10px 7px 12px; border-radius: 6px;
  background: rgba(10, 10, 12, 0.62); border-left: 3px solid #ED1C24;
  opacity: 0; transform: translateY(-4px);
  transition: opacity 260ms ease, transform 260ms ease;
}
.badge.show { opacity: 1; transform: translateY(0); }
.badge.subtle {
  /* <= ~80-100 nits on a 240-nit SDR white: dim gray text, no bright backdrop */
  background: transparent; border-left-color: rgba(237, 28, 36, 0.45);
  color: rgba(255, 255, 255, 0.25); font-size: 10px; padding: 4px 6px 4px 8px;
}
.split {
  position: absolute; left: 0; right: 0; bottom: 18px; display: flex; justify-content: space-between;
  padding: 0 18px; font: 600 11px/1 "Segoe UI", system-ui, sans-serif; letter-spacing: 0.12em;
  color: rgba(255,255,255,0.78);
}
.split[hidden] { display: none; }
.split span { background: rgba(10,10,12,0.6); padding: 6px 9px; border-radius: 5px; }
.split .right { border-right: 3px solid #ED1C24; }
`;

export class OledWatermark {
  readonly host: HTMLDivElement;
  private readonly badge: HTMLDivElement;
  private readonly split: HTMLDivElement;
  private readonly splitRight: HTMLSpanElement;
  private toastTimer: number | undefined;
  private shiftTimer: number | undefined;
  private shiftPhase = 0;
  private lastLabel = '';
  private mode: WatermarkMode = 'auto_toast';

  constructor() {
    this.host = document.createElement('div');
    this.host.setAttribute('data-radeon-vsr-watermark', '');
    const shadow = this.host.attachShadow({ mode: 'closed' });
    const style = document.createElement('style');
    style.textContent = STYLE;
    this.badge = document.createElement('div');
    this.badge.className = 'badge';
    this.split = document.createElement('div');
    this.split.className = 'split';
    this.split.hidden = true;
    const left = document.createElement('span');
    left.textContent = 'ORIGINAL';
    this.splitRight = document.createElement('span');
    this.splitRight.className = 'right';
    this.split.append(left, this.splitRight);
    shadow.append(style, this.badge, this.split);
  }

  place(left: number, top: number, width: number, height: number, zIndex: string): void {
    const s = this.host.style;
    s.left = `${left}px`;
    s.top = `${top}px`;
    s.width = `${width}px`;
    s.height = `${height}px`;
    s.zIndex = zIndex;
  }

  /** Called on every status change; shows a toast only when the label or mode changes. */
  update(mode: WatermarkMode, label: string, splitScreen: boolean, telemetry: string): void {
    const modeChanged = mode !== this.mode;
    this.mode = mode;

    this.split.hidden = !splitScreen;
    if (splitScreen) this.splitRight.textContent = `${label}  •  ${telemetry}`;

    this.badge.textContent = label;
    this.badge.classList.toggle('subtle', mode === 'subtle');

    if (mode === 'off') {
      this.hideBadge();
    } else if (mode === 'subtle') {
      window.clearTimeout(this.toastTimer);
      this.badge.classList.add('show');
      this.startPixelShift();
    } else if (modeChanged || label !== this.lastLabel) {
      this.stopPixelShift();
      this.badge.classList.add('show');
      window.clearTimeout(this.toastTimer);
      this.toastTimer = window.setTimeout(() => this.badge.classList.remove('show'), TOAST_MS);
    }
    this.lastLabel = label;
  }

  private hideBadge(): void {
    window.clearTimeout(this.toastTimer);
    this.stopPixelShift();
    this.badge.classList.remove('show');
  }

  private startPixelShift(): void {
    if (this.shiftTimer !== undefined) return;
    this.shiftTimer = window.setInterval(() => {
      // 2px OLED burn-in protection orbit every 3 minutes
      this.shiftPhase = (this.shiftPhase + 1) % 4;
      const dx = [0, 2, 2, 0][this.shiftPhase];
      const dy = [0, 0, 2, 2][this.shiftPhase];
      this.badge.style.translate = `${-dx}px ${dy}px`;
    }, PIXEL_SHIFT_PERIOD_MS);
  }

  private stopPixelShift(): void {
    if (this.shiftTimer !== undefined) window.clearInterval(this.shiftTimer);
    this.shiftTimer = undefined;
    this.badge.style.translate = '';
  }

  destroy(): void {
    this.hideBadge();
    this.host.remove();
  }
}
