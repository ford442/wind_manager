import type { GpuContext, NumericLimit, TierRequest, TieredGpuContext } from './device';
import type { PassTiming } from './profiler';
import type { AdapterCaps, BenchmarkResult, FeatureLevel, Tier, TierNeeds } from './tiers';

/** What an app gives {@link GpuApp} (src/gpu/app.ts) and what it gets back. */

export type GpuAppState =
  /** Requesting a device and building resources. */
  | 'starting'
  /** Frame loop running. */
  | 'running'
  /** Ready, loop not running (hidden tab or harness). */
  | 'idle'
  /** Device lost; requesting a new one and rebuilding. */
  | 'recovering'
  /** An uncaptured GPU error stopped the loop; `restart()` rebuilds. */
  | 'stopped'
  /** No device (unsupported, limits not met, or recovery gave up); `restart()` retries. */
  | 'failed';

/** One displayed frame. */
export interface FrameContext {
  enc: GPUCommandEncoder;
  /** This frame's color target. */
  view: GPUTextureView;
  width: number;
  height: number;
  /** Seconds since the previous displayed frame (clamped to 50 ms), or the harness step. */
  dt: number;
  /** Simulation frames that ran since the previous displayed frame. */
  steps: number;
  /** Timestamp slots for a profiler span in a sampled frame, else undefined. */
  timing: (span: string) => PassTiming | undefined;
}

/** One simulation frame. */
export interface StepContext {
  enc: GPUCommandEncoder;
  /** Size of the target the next displayed frame draws to. */
  width: number;
  height: number;
  /** This frame's part of the sim's profiler span ({@link SimOptions.span}), in a sampled frame. */
  timing: PassTiming | undefined;
  /**
   * A startup benchmark frame (before `onReady`): step as usual, but skip what
   * records the run (replay, instruments); the app resets after.
   */
  benchmark: boolean;
}

/** `held`: not paused, but it cannot step now (it waits for something it needs). */
export type SimState = 'running' | 'paused' | 'held';

export interface SimOptions<R> {
  state: () => SimState;
  /** Sim time one simulation frame covers (s): `dt × substeps`. */
  frameSeconds: () => number;
  /** Record one simulation frame into `s.enc`; the app submits it before anything else. */
  record: (resources: R, s: StepContext) => void;
  /** The profiler span of `record`. */
  span: string;
  /** Before a tier's benchmark: put the sim in the state of a run under way (t = 0 is unusually cheap). */
  prepareBenchmark?: (resources: R) => void;
}

/** Quality tiers of a page (src/gpu/tiers.ts). */
export interface TierOptions {
  /** Page id for the stored tier choice and the remembered benchmark ('slice', 'volume'). */
  page: string;
  /** Limits a tier needs on this adapter (a lower tier never needs more). */
  needs: (tier: Tier, caps: AdapterCaps) => TierNeeds;
  /** Configure the app's CPU-side state for `tier`; runs before every `build`. */
  apply: (tier: Tier) => void;
  /** Fall back to a compatibility-mode adapter when there is no core one. */
  compat?: boolean;
  /** Ask for `shader-f16` when the adapter has it (default false; `?f16=1|0` overrides). */
  f16?: boolean;
  /** Other features to ask for when the adapter has them. */
  features?: readonly GPUFeatureName[];
}

/** How the current tier was chosen. */
export interface TierInfo {
  tier: Tier;
  /** auto: limits, adapter class and benchmark; chosen: `?tier` or the menu; remembered: an earlier benchmark on this adapter. */
  source: 'auto' | 'chosen' | 'remembered' | 'recovered';
  /** Why a better tier was not taken. */
  notes: string[];
  /** Each benchmark run at startup, best tier first. */
  benchmarks: { tier: Tier; result: BenchmarkResult }[];
  adapter: string;
  featureLevel: FeatureLevel;
  /** `?gpu` profile being emulated, or null. */
  profile: string | null;
  shaderF16: boolean;
}

export interface FrameStats {
  fps: number;
  /** Smoothed wall-clock ms per frame. */
  frameMs: number;
}

export interface GpuAppOptions<R> {
  label: string;
  canvas: HTMLCanvasElement;
  /** Element the canvas fills; its size drives the backing store (canvas mode). */
  container?: HTMLElement;
  /** Render offscreen at a fixed size and never start the loop (`?harness`). */
  offscreen?: { width: number; height: number } | null;
  /**
   * Ask for an extended-range canvas (`rgba16float`, tone mapping
   * `extended`); `extendedRange` says whether the browser granted it. The
   * offscreen harness target stays `rgba8unorm`.
   */
  hdr?: boolean;
  /** Limits to request without `tiers`; called again on every recovery. */
  limits?: () => Partial<Record<NumericLimit, number>>;
  /** Check the adapter (e.g. buffer sizes) before a device is created (without `tiers`). */
  checkAdapter?: (limits: GPUSupportedLimits) => void;
  /** Quality tiers: pick the best tier the adapter allows (see the class comment). */
  tiers?: TierOptions;
  /**
   * Override the device request (default: `requestTieredDevice(req)` with
   * `tiers`, else `requestGpuDeviceWithLimits(limits(), checkAdapter)`).
   * `req` is null without `tiers`.
   */
  requestDevice?: (req: TierRequest | null) => Promise<GpuContext | TieredGpuContext>;
  /** Profiler span names (timestamp pairs). */
  spans?: readonly string[];
  /** The spans whose cost follows the number of pixels drawn (for the render scale). */
  pixelSpans?: readonly string[];
  /** The simulation; without it only `frame` runs. */
  sim?: SimOptions<R>;
  /** Create every GPU resource on `gpu.device`. Called at start and after each recovery. */
  build: (gpu: GpuContext, format: GPUTextureFormat) => Promise<R>;
  /** Release `build`'s resources (the device may already be lost). */
  destroy?: (resources: R) => void;
  /** After `build`: reset the sim, sync the UI. `recovered` is true after a device loss. */
  onReady?: (resources: R, gpu: GpuContext, recovered: boolean) => void;
  /** Draw one displayed frame into `f.enc`; the app submits it. */
  frame: (resources: R, f: FrameContext) => void;
  /**
   * What `frame` draws only changes with the simulation: between two
   * simulation frames (a fast display, slow motion, pause) redraw at most this
   * often (ms). Default: draw at every display refresh.
   */
  redrawMs?: number;
  /** The render scale changed (a second canvas follows `renderScale` too). */
  onRenderScale?: () => void;
  /** True while the canvas must keep its size (a recording). */
  holdRenderScale?: () => boolean;
  /** After each looped frame is submitted (HUD, periodic readbacks). */
  afterFrame?: (resources: R, stats: FrameStats) => void;
  /**
   * After every frame's submit, looped or harness (`run`): start the
   * `mapAsync` of readbacks the frame copied (never awaited here).
   */
  afterSubmit?: (resources: R) => void;
  /** State changes for the status panel / HUD. */
  onState?: (state: GpuAppState, message: string) => void;
  /** An uncaptured GPU error; return 'continue' to keep the loop running. */
  onGpuError?: (kind: GpuErrorKind, message: string) => 'stop' | 'continue';
}

export type GpuErrorKind = 'validation' | 'out-of-memory' | 'internal';
