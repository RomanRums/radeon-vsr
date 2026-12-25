// Radeon VSR WebGPU pipeline: 1 shared GPUDevice per document, YCbCr pre-pass,
// ArtCNN C4F16/C4F32 luma 2x (storage buffers + 16x16 workgroup tiling), Catmull-Rom chroma
// and OLED ITM into an rgba16float Display-P3 extended canvas.

import preWgsl from '../../shaders/wgsl/pre_deband_ycbcr.wgsl';
import artcnnWgsl from '../../shaders/wgsl/artcnn_luma_f16.wgsl';
import finalWgsl from '../../shaders/wgsl/oled_itm_p3_hdr.wgsl';
import modelManifest from '../../models/manifest.json';
import type { GpuPerfTier, GpuProfileInfo, RadeonGeneration } from './protocol';
import { sha256Hex } from './sha256';

export type Tier = 'enhance1x' | 'q1' | 'q2' | 'q3' | 'q4';
export type ModelId = 'ArtCNN_C4F16_DN' | 'ArtCNN_C4F32_DN';
export type QualitySetting = 'auto' | 'q1' | 'q2' | 'q3' | 'q4';

export interface TierConfig {
  model: ModelId | null;
  deband: number;
  deblock: number;
  cas: number;
  antiRinging: number;
  blend: number;
}

export const TIER_CONFIGS: Record<Tier, TierConfig> = {
  enhance1x: { model: null, deband: 0.45, deblock: 0.35, cas: 0.35, antiRinging: 0, blend: 1 },
  q1: { model: 'ArtCNN_C4F16_DN', deband: 0.3, deblock: 0.25, cas: 0, antiRinging: 0, blend: 1 },
  q2: { model: 'ArtCNN_C4F32_DN', deband: 0.35, deblock: 0.3, cas: 0, antiRinging: 0.25, blend: 0.9 },
  q3: { model: 'ArtCNN_C4F32_DN', deband: 0.6, deblock: 0.45, cas: 0, antiRinging: 0.5, blend: 1 },
  q4: { model: 'ArtCNN_C4F32_DN', deband: 0.85, deblock: 0.85, cas: 0, antiRinging: 0.65, blend: 1 },
};

const TIER_ORDER: Tier[] = ['enhance1x', 'q1', 'q2', 'q3', 'q4'];
export const FRAMETIME_BUDGET_MS = 13.5;

/** Fallback WebGPU adapter classifier when native daemon is not connected. */
export function classifyWebGpuAdapter(adapterDescription: string): GpuProfileInfo {
  const lower = adapterDescription.toLowerCase();
  const m = /\brx[\s-]?(\d{4})(?:\s*(xtx|xt|gre|m|s))?/i.exec(lower);
  let generation: RadeonGeneration = 'other_amd';
  let tier: GpuPerfTier = 'flagship';

  if (m) {
    const model = Number(m[1]);
    const suffix = (m[2] ?? '').toLowerCase();
    const isMobile = suffix === 'm' || suffix === 's';
    if (model >= 9000) {
      generation = 'rdna4';
      tier = model >= 9070 ? 'flagship' : 'performance';
    } else if (model >= 7000) {
      generation = 'rdna3';
      tier = model >= 7900 && !isMobile ? 'flagship' : model >= 7700 && !isMobile ? 'performance' : 'mainstream';
    } else if (model >= 6000) {
      generation = 'rdna2';
      tier = model >= 6700 && suffix !== 's' ? 'performance' : model >= 6600 ? 'mainstream' : 'entry';
    }
  } else if (lower.includes('rdna-4') || lower.includes('rdna4') || lower.includes('gfx12')) {
    generation = 'rdna4';
    tier = 'flagship';
  } else if (lower.includes('rdna-3') || lower.includes('rdna3') || lower.includes('gfx11')) {
    generation = 'rdna3';
    tier = 'performance';
  } else if (lower.includes('rdna-2') || lower.includes('rdna2') || lower.includes('gfx103')) {
    generation = 'rdna2';
    tier = 'mainstream';
  } else if (lower && !lower.includes('amd') && !lower.includes('radeon')) {
    generation = 'non_amd';
    tier = 'mainstream';
  }

  const has_wmma = generation === 'rdna3' || generation === 'rdna4';
  const supported_rx_series = generation === 'rdna2' || generation === 'rdna3' || generation === 'rdna4';
  return {
    adapter_name: adapterDescription || 'WebGPU Adapter',
    vendor_id: generation === 'non_amd' ? 0 : 0x1002,
    device_id: 0,
    vram_mb: tier === 'entry' ? 4096 : tier === 'mainstream' ? 8192 : 16384,
    generation,
    tier,
    has_wmma,
    low_vram_mode: tier === 'entry',
    prefer_artcnn_directml_60fps: tier === 'entry' || tier === 'mainstream',
    supported_rx_series,
  };
}

/** Mirrors radeon-vsr-core::policy::QualityPolicyState::select_quality_for_gpu (RX 6000/7000/9000). */
export function selectTier(
  quality: QualitySetting,
  srcWidth: number,
  srcHeight: number,
  fps: number,
  outputScale: number,
  ceiling: Tier | null,
  gpu?: GpuProfileInfo | null,
): Tier {
  // Never feed >= 1800p into a 2x model (would produce 8K); no upscale needed -> 1x path.
  if (srcHeight >= 1800 || srcWidth >= 3200 || outputScale < 1.2) return 'enhance1x';
  let base: Tier;
  if (quality === 'auto') {
    const isLowRes = srcHeight <= 720;
    const is30fps = fps <= 31;
    const tier = gpu?.tier ?? 'flagship';
    const hasWmma = gpu?.has_wmma ?? true;
    const vramMb = gpu?.vram_mb ?? 16384;

    if (tier === 'flagship') {
      base = isLowRes && is30fps ? 'q4' : 'q3';
    } else if (tier === 'performance') {
      if (isLowRes && is30fps) base = hasWmma || vramMb >= 12000 ? 'q4' : 'q3';
      else if (isLowRes || is30fps || hasWmma) base = 'q3';
      else base = 'q2';
    } else if (tier === 'mainstream') {
      if (isLowRes && is30fps) base = 'q3';
      else if (isLowRes || is30fps) base = 'q2';
      else base = 'q1';
    } else {
      base = isLowRes && is30fps ? 'q2' : 'q1';
    }
  } else {
    base = quality;
  }
  if (ceiling && TIER_ORDER.indexOf(ceiling) < TIER_ORDER.indexOf(base)) return ceiling;
  return base;
}

export function stepDownTier(t: Tier): Tier | null {
  switch (t) {
    case 'q4': return 'q3';
    case 'q3': return 'q2';
    case 'q2': return 'q1';
    default: return null;
  }
}

// ---------------------------------------------------------------------------
// FP16 helpers
// ---------------------------------------------------------------------------
const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

export function f32ToF16Bits(v: number): number {
  f32Scratch[0] = v;
  const x = u32Scratch[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >> (1 - exp);
    return sign | ((mant + 0x1000) >> 13);
  }
  const rounded = (exp << 10) | (mant >> 13);
  return sign | (rounded + ((mant >> 12) & 1));
}

export function f16BitsToF32(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) return sign * mant * 2 ** -24;
  if (exp === 31) return mant ? NaN : sign * Infinity;
  return sign * (1 + mant / 1024) * 2 ** (exp - 15);
}

// ---------------------------------------------------------------------------
// RVS1 weight packs
// ---------------------------------------------------------------------------
export const RVS1_MAGIC = 0x31535652;

export interface Rvs1Header {
  filters: number;
  groups: number;
  numHidden: number;
  offL0: number;
  offHidden: number;
  offL6: number;
}

export function parseRvs1(bytes: ArrayBuffer): { header: Rvs1Header; payload: Uint8Array<ArrayBuffer> } {
  if (bytes.byteLength < 32) throw new Error('RVS1: file too small');
  const dv = new DataView(bytes);
  if (dv.getUint32(0, true) !== RVS1_MAGIC || dv.getUint32(4, true) !== 1) {
    throw new Error('RVS1: bad magic/version');
  }
  const header: Rvs1Header = {
    filters: dv.getUint32(8, true),
    groups: dv.getUint32(12, true),
    numHidden: dv.getUint32(16, true),
    offL0: dv.getUint32(20, true),
    offHidden: dv.getUint32(24, true),
    offL6: dv.getUint32(28, true),
  };
  if (header.groups * 4 !== header.filters || header.numHidden !== 5 || header.groups > 8) {
    throw new Error('RVS1: unsupported topology');
  }
  return { header, payload: new Uint8Array(bytes, 32) };
}

interface ManifestEntry { file: string; sha256: string }

export async function fetchVerifiedWeights(
  modelId: ModelId,
  resolveUrl: (file: string) => string,
): Promise<ArrayBuffer> {
  const entry = (modelManifest.webgpu_models as Record<string, ManifestEntry>)[modelId];
  if (!entry) throw new Error(`Unknown model ${modelId}`);
  const resp = await fetch(resolveUrl(entry.file));
  if (!resp.ok) throw new Error(`Failed to fetch ${entry.file}: HTTP ${resp.status}`);
  const bytes = await resp.arrayBuffer();
  const digest = sha256Hex(new Uint8Array(bytes));
  if (digest !== entry.sha256.toLowerCase()) {
    throw new Error(`SHA-256 mismatch for ${entry.file}`);
  }
  return bytes;
}

export interface LoadedWeights {
  modelId: ModelId;
  header: Rvs1Header;
  buffer: GPUBuffer;
}

// ---------------------------------------------------------------------------
// Shared GPU context (1 GPUDevice per document)
// ---------------------------------------------------------------------------
export interface ArtCnnPipelines {
  conv0: GPUComputePipeline;
  convHidden: GPUComputePipeline;
  conv6: GPUComputePipeline;
}

export interface GpuContext {
  device: GPUDevice;
  prePipeline: GPUComputePipeline;
  artPipelines: Map<number, ArtCnnPipelines>;
  artLayout: GPUBindGroupLayout;
  finalPipeline: GPURenderPipeline;
  sampler: GPUSampler;
  dummyRead: GPUBuffer;
  dummyWrite: GPUBuffer;
  resolveUrl: (file: string) => string;
  weights: Map<ModelId, Promise<LoadedWeights>>;
  lost: boolean;
  adapterDescription: string;
  gpuProfile: GpuProfileInfo;
}

let sharedCtx: Promise<GpuContext | null> | null = null;
let releasingCtx: Promise<void> | null = null;
const deviceLostListeners = new Set<() => void>();

export function onGpuDeviceLost(listener: () => void): () => void {
  deviceLostListeners.add(listener);
  return () => deviceLostListeners.delete(listener);
}

async function checkModule(module: GPUShaderModule, label: string): Promise<void> {
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) {
    throw new Error(
      `WGSL ${label}: ` + errors.map((e) => `${e.lineNum}:${e.linePos} ${e.message}`).join(' | '),
    );
  }
}

async function createGpuContext(resolveUrl: (file: string) => string): Promise<GpuContext | null> {
  if (!('gpu' in navigator) || !navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter || !adapter.features.has('shader-f16')) return null;

  const lim = adapter.limits;
  const device = await adapter.requestDevice({
    label: 'radeon-vsr',
    requiredFeatures: ['shader-f16'],
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
      maxBufferSize: Math.min(lim.maxBufferSize, 1024 * 1024 * 1024),
    },
  });

  const preModule = device.createShaderModule({ label: 'pre_deband_ycbcr', code: preWgsl });
  const artModule = device.createShaderModule({ label: 'artcnn_luma_f16', code: artcnnWgsl });
  const finalModule = device.createShaderModule({ label: 'oled_itm_p3_hdr', code: finalWgsl });
  await Promise.all([
    checkModule(preModule, 'pre_deband_ycbcr'),
    checkModule(artModule, 'artcnn_luma_f16'),
    checkModule(finalModule, 'oled_itm_p3_hdr'),
  ]);

  const ro: GPUBufferBindingLayout = { type: 'read-only-storage' };
  const rw: GPUBufferBindingLayout = { type: 'storage' };
  const artLayout = device.createBindGroupLayout({
    label: 'artcnn-layout',
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: ro },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: ro },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: ro },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: ro },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: rw },
      { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: rw },
    ],
  });
  const artPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [artLayout] });

  const buildArtSet = async (groups: number): Promise<ArtCnnPipelines> => {
    const constants = { GROUPS: groups };
    const [conv0, convHidden, conv6] = await Promise.all([
      device.createComputePipelineAsync({
        label: `artcnn_conv0_g${groups}`,
        layout: artPipelineLayout,
        compute: { module: artModule, entryPoint: 'conv0', constants },
      }),
      device.createComputePipelineAsync({
        label: `artcnn_hidden_g${groups}`,
        layout: artPipelineLayout,
        compute: { module: artModule, entryPoint: 'conv_hidden', constants },
      }),
      device.createComputePipelineAsync({
        label: `artcnn_conv6_g${groups}`,
        layout: artPipelineLayout,
        compute: { module: artModule, entryPoint: 'conv6_d2s', constants },
      }),
    ]);
    return { conv0, convHidden, conv6 };
  };

  const [prePipeline, artG4, artG8, finalPipeline] = await Promise.all([
    device.createComputePipelineAsync({
      label: 'pre_deband',
      layout: 'auto',
      compute: { module: preModule, entryPoint: 'main' },
    }),
    buildArtSet(4),
    buildArtSet(8),
    device.createRenderPipelineAsync({
      label: 'oled_itm_p3',
      layout: 'auto',
      vertex: { module: finalModule, entryPoint: 'vs_main' },
      fragment: { module: finalModule, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list' },
    }),
  ]);
  const artPipelines = new Map<number, ArtCnnPipelines>([
    [4, artG4],
    [8, artG8],
  ]);

  const mk = (size: number, label: string) =>
    device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE });

  const info = adapter.info;
  const adapterDescription = `${info?.vendor ?? ''} ${info?.architecture ?? ''} ${info?.description ?? ''}`.trim();
  const ctx: GpuContext = {
    device,
    prePipeline,
    artPipelines,
    artLayout,
    finalPipeline,
    sampler: device.createSampler({ magFilter: 'linear', minFilter: 'linear' }),
    dummyRead: mk(16, 'dummy-read'),
    dummyWrite: mk(16, 'dummy-write'),
    resolveUrl,
    weights: new Map(),
    lost: false,
    adapterDescription,
    gpuProfile: classifyWebGpuAdapter(adapterDescription),
  };

  void device.lost.then(() => {
    ctx.lost = true;
    if (sharedCtx) sharedCtx = null;
    for (const cb of deviceLostListeners) {
      try {
        cb();
      } catch {
        /* ignore listener errors */
      }
    }
  });
  return ctx;
}

export async function getGpuContext(resolveUrl: (file: string) => string): Promise<GpuContext | null> {
  if (releasingCtx) {
    await releasingCtx.catch(() => undefined);
  }
  if (!sharedCtx) {
    sharedCtx = createGpuContext(resolveUrl).catch((err) => {
      console.warn('[Radeon VSR] WebGPU init failed:', err);
      sharedCtx = null;
      return null;
    });
  }
  const ctx = await sharedCtx;
  if (ctx && ctx.lost) {
    sharedCtx = null;
    return null;
  }
  return ctx;
}

/** Releases the shared device entirely (Game Yield: hands all VRAM back to the game). */
export async function releaseGpuContext(): Promise<void> {
  const p = sharedCtx;
  sharedCtx = null;
  const work = (async () => {
    const ctx = p ? await p.catch(() => null) : null;
    if (ctx && !ctx.lost) {
      ctx.lost = true;
      ctx.device.destroy();
    }
  })();
  releasingCtx = work;
  try {
    await work;
  } finally {
    if (releasingCtx === work) releasingCtx = null;
  }
}

export function loadWeights(ctx: GpuContext, modelId: ModelId): Promise<LoadedWeights> {
  let p = ctx.weights.get(modelId);
  if (!p) {
    p = (async () => {
      const bytes = await fetchVerifiedWeights(modelId, ctx.resolveUrl);
      const { header, payload } = parseRvs1(bytes);
      const buffer = ctx.device.createBuffer({
        label: `weights-${modelId}`,
        size: Math.ceil(payload.byteLength / 4) * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      ctx.device.queue.writeBuffer(buffer, 0, payload);
      return { modelId, header, buffer };
    })();
    p.catch(() => ctx.weights.delete(modelId));
    ctx.weights.set(modelId, p);
  }
  return p;
}

const align4 = (n: number) => Math.ceil(n / 4) * 4;

// ---------------------------------------------------------------------------
// ArtCNN runner (7 compute dispatches, 3 ping-pong feature buffers)
// ---------------------------------------------------------------------------
export class ArtCnnRunner {
  readonly luma2x: GPUBuffer;
  private readonly feats: GPUBuffer[];
  private readonly uniforms: GPUBuffer[] = [];
  private readonly bindGroups: GPUBindGroup[] = [];

  static featureBytes(width: number, height: number, groups: number): number {
    return width * height * groups * 8;
  }

  constructor(
    private readonly ctx: GpuContext,
    readonly weights: LoadedWeights,
    readonly width: number,
    readonly height: number,
    lumaIn: GPUBuffer,
    antiRinging: number,
  ) {
    const { device } = ctx;
    const g = weights.header.groups;
    const featSize = ArtCnnRunner.featureBytes(width, height, g);
    const usage = GPUBufferUsage.STORAGE;
    this.feats = [0, 1, 2].map((i) => device.createBuffer({ label: `artcnn-feat-${i}`, size: featSize, usage }));
    this.luma2x = device.createBuffer({
      label: 'artcnn-luma2x',
      size: align4(width * height * 4 * 2),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    const [A, B, C] = this.feats;
    const { dummyRead: dR, dummyWrite: dW } = ctx;
    // [luma_in, feat_in, feat_skip, feat_out, luma_2x_out, layerIdx, relu]
    const plan: Array<[GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer, number, number]> = [
      [lumaIn, dR, dR, A, dW, 0, 0], // conv0 -> A (skip)
      [dR, A, dR, B, dW, 0, 1], // hidden 1 + ReLU
      [dR, B, dR, C, dW, 1, 1], // hidden 2 + ReLU
      [dR, C, dR, B, dW, 2, 1], // hidden 3 + ReLU
      [dR, B, dR, C, dW, 3, 1], // hidden 4 + ReLU
      [dR, C, A, B, dW, 4, 0], // hidden 5 + long skip (A)
      [lumaIn, B, dR, dW, this.luma2x, 0, 0], // conv6 + depth-to-space
    ];

    plan.forEach(([lumaB, fin, fskip, fout, l2x, layerIdx, relu], i) => {
      const ub = device.createBuffer({
        label: `artcnn-params-${i}`,
        size: 48,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.uniforms.push(ub);
      this.writeParams(i, layerIdx, relu, i === 6 ? antiRinging : 0);
      this.bindGroups.push(
        device.createBindGroup({
          layout: ctx.artLayout,
          entries: [
            { binding: 0, resource: { buffer: ub } },
            { binding: 1, resource: { buffer: weights.buffer } },
            { binding: 2, resource: { buffer: lumaB } },
            { binding: 3, resource: { buffer: fin } },
            { binding: 4, resource: { buffer: fskip } },
            { binding: 5, resource: { buffer: fout } },
            { binding: 6, resource: { buffer: l2x } },
          ],
        }),
      );
    });
  }

  private writeParams(i: number, layerIdx: number, relu: number, antiRinging: number): void {
    const h = this.weights.header;
    const ab = new ArrayBuffer(48);
    const dv = new DataView(ab);
    dv.setUint32(0, this.width, true);
    dv.setUint32(4, this.height, true);
    dv.setUint32(8, h.groups, true);
    dv.setUint32(12, layerIdx, true);
    dv.setUint32(16, h.offL0, true);
    dv.setUint32(20, h.offHidden, true);
    dv.setUint32(24, h.offL6, true);
    dv.setUint32(28, relu, true);
    dv.setFloat32(32, antiRinging, true);
    this.ctx.device.queue.writeBuffer(this.uniforms[i], 0, ab);
  }

  setAntiRinging(v: number): void {
    this.writeParams(6, 0, 0, v);
  }

  encode(pass: GPUComputePassEncoder): void {
    const wx = Math.ceil(this.width / 16);
    const wy = Math.ceil(this.height / 16);
    const pipes = this.ctx.artPipelines.get(this.weights.header.groups);
    if (!pipes) throw new Error(`No ArtCNN pipeline for groups=${this.weights.header.groups}`);
    for (let i = 0; i < 7; i++) {
      pass.setPipeline(i === 0 ? pipes.conv0 : i === 6 ? pipes.conv6 : pipes.convHidden);
      pass.setBindGroup(0, this.bindGroups[i]);
      pass.dispatchWorkgroups(wx, wy, 1);
    }
  }

  destroy(): void {
    for (const b of this.feats) b.destroy();
    for (const b of this.uniforms) b.destroy();
    this.luma2x.destroy();
  }
}

// ---------------------------------------------------------------------------
// Full-frame renderer (video -> canvas)
// ---------------------------------------------------------------------------
export interface RenderSettings {
  tier: Tier;
  hdrItm: boolean;
  maxNits: number;
  sdrWhiteNits: number;
  splitScreen: boolean;
  uvRect: [number, number, number, number];
}

export class VsrRenderer {
  private readonly context: GPUCanvasContext;
  private configuredHdr: boolean | null = null;
  private key = '';
  private srcW = 0;
  private srcH = 0;
  private luma: GPUBuffer | null = null;
  private cbcr: GPUBuffer | null = null;
  private runner: ArtCnnRunner | null = null;
  private readonly preUniform: GPUBuffer;
  private readonly displayUniform: GPUBuffer;
  private activeTier: Tier = 'enhance1x';
  private destroyed = false;

  constructor(private readonly ctx: GpuContext, readonly canvas: HTMLCanvasElement) {
    const ctx2 = canvas.getContext('webgpu');
    if (!ctx2) throw new Error('WebGPU canvas context unavailable');
    this.context = ctx2;
    const u = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.preUniform = ctx.device.createBuffer({ label: 'pre-params', size: 32, usage: u });
    this.displayUniform = ctx.device.createBuffer({ label: 'display-params', size: 64, usage: u });
  }

  get tier(): Tier {
    return this.activeTier;
  }

  get modelId(): ModelId | null {
    return this.runner?.weights.modelId ?? null;
  }

  get gpuProfile(): GpuProfileInfo {
    return this.ctx.gpuProfile;
  }

  get isDeviceLost(): boolean {
    return this.ctx.lost;
  }

  isPreparedFor(srcW: number, srcH: number, tier: Tier): boolean {
    return this.key === `${srcW}x${srcH}:${tier}`;
  }

  /** Allocates buffers/weights for a stream. Falls back C4F32 -> C4F16 -> 1x if VRAM limits are hit. */
  async prepare(srcW: number, srcH: number, tier: Tier): Promise<Tier> {
    const { device } = this.ctx;
    const maxBinding = device.limits.maxStorageBufferBindingSize;
    let chosen: Tier = tier;
    let model = TIER_CONFIGS[chosen].model;
    if (model === 'ArtCNN_C4F32_DN' && ArtCnnRunner.featureBytes(srcW, srcH, 8) > maxBinding) {
      chosen = 'q1';
      model = 'ArtCNN_C4F16_DN';
    }
    if (model === 'ArtCNN_C4F16_DN' && ArtCnnRunner.featureBytes(srcW, srcH, 4) > maxBinding) {
      chosen = 'enhance1x';
      model = null;
    }
    const weights = model ? await loadWeights(this.ctx, model) : null;
    if (this.destroyed) return chosen;

    if (srcW !== this.srcW || srcH !== this.srcH || !this.luma || !this.cbcr) {
      this.luma?.destroy();
      this.cbcr?.destroy();
      this.luma = device.createBuffer({ label: 'luma', size: align4(srcW * srcH * 2), usage: GPUBufferUsage.STORAGE });
      this.cbcr = device.createBuffer({ label: 'cbcr', size: srcW * srcH * 4, usage: GPUBufferUsage.STORAGE });
      this.srcW = srcW;
      this.srcH = srcH;
      this.runner?.destroy();
      this.runner = null;
    }

    const cfg = TIER_CONFIGS[chosen];
    if (weights) {
      if (!this.runner || this.runner.weights !== weights) {
        this.runner?.destroy();
        this.runner = new ArtCnnRunner(this.ctx, weights, srcW, srcH, this.luma, cfg.antiRinging);
      } else {
        this.runner.setAntiRinging(cfg.antiRinging);
      }
    } else {
      this.runner?.destroy();
      this.runner = null;
    }

    const ab = new ArrayBuffer(32);
    const dv = new DataView(ab);
    dv.setUint32(0, srcW, true);
    dv.setUint32(4, srcH, true);
    dv.setFloat32(8, cfg.deband, true);
    dv.setFloat32(12, cfg.deblock, true);
    dv.setUint32(16, weights ? 0 : 1, true);
    dv.setFloat32(20, cfg.cas, true);
    device.queue.writeBuffer(this.preUniform, 0, ab);

    this.activeTier = chosen;
    this.key = `${srcW}x${srcH}:${tier}`;
    return chosen;
  }

  private configure(hdr: boolean): void {
    if (this.configuredHdr === hdr) return;
    this.context.configure({
      device: this.ctx.device,
      format: 'rgba16float',
      colorSpace: 'display-p3',
      toneMapping: { mode: hdr ? 'extended' : 'standard' },
      alphaMode: 'opaque',
    });
    this.configuredHdr = hdr;
  }

  /** Encodes + submits one frame. Throws synchronously on DRM/CORS (importExternalTexture). */
  render(video: HTMLVideoElement, s: RenderSettings): Promise<number> {
    if (!this.luma || !this.cbcr) throw new Error('renderer not prepared');
    const { device } = this.ctx;
    this.configure(s.hdrItm);

    const external = device.importExternalTexture({ source: video });
    const cfg = TIER_CONFIGS[this.activeTier];
    const lumaOut = this.runner ? this.runner.luma2x : this.luma;
    const lumaW = this.runner ? this.srcW * 2 : this.srcW;
    const lumaH = this.runner ? this.srcH * 2 : this.srcH;

    const ab = new ArrayBuffer(64);
    const dv = new DataView(ab);
    dv.setUint32(0, this.srcW, true);
    dv.setUint32(4, this.srcH, true);
    dv.setUint32(8, lumaW, true);
    dv.setUint32(12, lumaH, true);
    dv.setUint32(16, this.canvas.width, true);
    dv.setUint32(20, this.canvas.height, true);
    dv.setUint32(24, s.hdrItm ? 1 : 0, true);
    dv.setUint32(28, s.splitScreen ? 1 : 0, true);
    dv.setFloat32(32, s.maxNits, true);
    dv.setFloat32(36, s.sdrWhiteNits, true);
    dv.setFloat32(40, 0.5, true);
    dv.setFloat32(44, cfg.blend, true);
    s.uvRect.forEach((v, i) => dv.setFloat32(48 + i * 4, v, true));
    device.queue.writeBuffer(this.displayUniform, 0, ab);

    const preBg = device.createBindGroup({
      layout: this.ctx.prePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.preUniform } },
        { binding: 1, resource: external },
        { binding: 2, resource: this.ctx.sampler },
        { binding: 3, resource: { buffer: this.luma } },
        { binding: 4, resource: { buffer: this.cbcr } },
      ],
    });
    const finalBg = device.createBindGroup({
      layout: this.ctx.finalPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.displayUniform } },
        { binding: 1, resource: { buffer: lumaOut } },
        { binding: 2, resource: { buffer: this.cbcr } },
        { binding: 3, resource: external },
        { binding: 4, resource: this.ctx.sampler },
      ],
    });

    const t0 = performance.now();
    const enc = device.createCommandEncoder({ label: 'radeon-vsr-frame' });
    const cpass = enc.beginComputePass();
    cpass.setPipeline(this.ctx.prePipeline);
    cpass.setBindGroup(0, preBg);
    cpass.dispatchWorkgroups(Math.ceil(this.srcW / 16), Math.ceil(this.srcH / 16));
    this.runner?.encode(cpass);
    cpass.end();

    const rpass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    rpass.setPipeline(this.ctx.finalPipeline);
    rpass.setBindGroup(0, finalBg);
    rpass.draw(3);
    rpass.end();

    device.queue.submit([enc.finish()]);
    return device.queue.onSubmittedWorkDone().then(() => performance.now() - t0);
  }

  destroy(): void {
    this.destroyed = true;
    this.runner?.destroy();
    this.luma?.destroy();
    this.cbcr?.destroy();
    this.preUniform.destroy();
    this.displayUniform.destroy();
    this.runner = null;
    this.luma = null;
    this.cbcr = null;
    try {
      this.context.unconfigure();
    } catch {
      /* device already lost */
    }
  }
}
