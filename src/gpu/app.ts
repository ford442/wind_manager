import {
  requestGpuDeviceWithLimits, requestTieredDevice,
  type GpuContext, type NumericLimit, type TierRequest, type TieredGpuContext,
} from './device';
import {
  benchmarkVerdict, median,
  type AdapterCaps, type BenchmarkResult, type FeatureLevel, type Tier, type TierNeeds,
} from './tiers';
import {
  readScaleChoice, readTierSettings, recalledBenchmark, rememberBenchmark, saveScaleChoice, saveTierChoice,
  type ScaleChoice,
} from './tierSettings';
import { canvasToneMapping, configureWebGPUCanvas, getWebGPUContext } from './canvas';
import { createCanvasSizer, type CanvasSizer } from './canvasSize';
import { FrameClock } from './frameClock';
import { GpuProfiler, spanPart, type PassTiming, type SpanTimes } from './profiler';
import { RenderScaleGovernor, type FrameCost } from './renderScale';
import { textureToPngDataUrl } from './readback';

/**
 * One WebGPU app: device, render target, frame loop and recovery.
 *
 * The slice (`src/main.ts`) and the yard volume (`src/volume/main.ts`) each
 * build one `GpuApp` and supply what is theirs: the limits they need, a
 * `build` that creates every GPU resource from the app's CPU-side state, a
 * `sim.record` that records one simulation frame and a `frame` that draws the
 * result, each into the encoder it is given. Everything else lives here:
 *
 * - **Device**: adapter + device with explicit limits. With `tiers`, the best
 *   quality tier the adapter allows (src/gpu/tiers.ts): the app's `apply`
 *   configures its CPU-side state for that tier before `build`, and at first
 *   start (canvas pages) a short benchmark times a few frames and steps down a
 *   tier, rebuilding on the same device, while a frame is over budget. The
 *   chosen tier is remembered per adapter; `setTier` switches on a new device.
 * - **Recovery**: when the device is lost (driver reset, GPU process crash, or
 *   `device.destroy()` by anything but `dispose`), the frame loop stops, the
 *   old resources are released, and a new device is requested (with backoff)
 *   and passed to `build` again. The app resets its sim from the same
 *   parameters in `onReady(…, recovered = true)`; field state on the lost
 *   device is gone, the configuration is not. No page reload. A device lost
 *   `MAX_LOSSES` times within `LOSS_WINDOW_MS` is not retried automatically:
 *   the app goes to 'failed' and the status panel offers `restart()`.
 * - **Errors**: `uncapturederror` goes to `onGpuError`. By default the loop
 *   stops (a validation error is a bug, and every later frame would repeat
 *   it) and the status panel offers `restart()`, which runs the recovery path.
 * - **Target**: the canvas (configured explicitly, reconfigured on resize and
 *   on a new device) or, for `?harness` pages, an offscreen `rgba8unorm`
 *   texture that `snapshot()` can read back.
 * - **Profiling**: a `GpuProfiler` with the app's named spans when the
 *   adapter has `timestamp-query`.
 * - **Frame loop**: `requestAnimationFrame`, stopped while the tab is hidden.
 *   Each displayed frame runs the simulation frames that are due
 *   (src/gpu/frameClock.ts), so sim speed does not depend on the display. In
 *   harness mode frames run only through `run(frames)`, one simulation frame
 *   each. The loop skips a refresh while the GPU is behind.
 * - **Submits**: every simulation frame is its own command buffer, submitted
 *   before the next is recorded, and drawing is one more. Queue writes and
 *   submits run in order, so each may `writeBuffer` its uniforms: two
 *   simulation frames in one command buffer would both read the second's.
 * - **Resolution**: the canvas follows its element's device pixels
 *   (src/gpu/canvasSize.ts) times a render scale, which a governor lowers
 *   while the GPU is over budget (src/gpu/renderScale.ts).
 */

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

/** Attempts and first delay for requesting a new device after a loss. */
const RECOVERY_ATTEMPTS = 5;
const RECOVERY_DELAY_MS = 250;
/**
 * A device that keeps getting lost (a driver that resets whenever this app
 * presents, a GPU process crash loop) is not recovered forever: after this
 * many losses within `LOSS_WINDOW_MS` the app stops in 'failed' and waits for
 * `restart()`.
 */
const MAX_LOSSES = 3;
const LOSS_WINDOW_MS = 30_000;

/** Startup benchmark: frames to warm up (pipelines, caches), then frames timed. */
const BENCH_WARM = 3;
const BENCH_FRAMES = 8;

/**
 * The loop waits while two or more displayed frames are unfinished on the GPU
 * and the oldest was submitted longer ago than this (ms). Browsers do not
 * reliably slow `requestAnimationFrame` down for a busy WebGPU queue; without
 * the wait, frames would pile up there (input lags, and the clock and the
 * render scale would take a drowning GPU for an idle one).
 */
const GPU_LAG_MS = 50;

const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e));
const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export class GpuApp<R> {
  state: GpuAppState = 'starting';
  /** Current device context; null while starting, recovering or failed. */
  gpu: GpuContext | null = null;
  /** Current resources from `build`; null while starting, recovering or failed. */
  resources: R | null = null;
  profiler: GpuProfiler | null = null;
  /** Incremented each time a device is acquired (1 after start, 2 after the first recovery…). */
  generation = 0;
  readonly stats: FrameStats = { fps: 0, frameMs: 0 };
  /** Color target format (the canvas's preferred format or `rgba16float` for `hdr`, `rgba8unorm` offscreen). */
  format: GPUTextureFormat = 'rgba8unorm';
  /** The canvas shows values above 1 (`hdr` asked for and the browser applied `extended` tone mapping). */
  extendedRange = false;
  /** The current quality tier and how it was chosen (null without `tiers` or before the first device). */
  tierInfo: TierInfo | null = null;
  /** Runs the sim at real time × `clock.speed`. */
  readonly clock = new FrameClock();
  /** 'auto': the governor picks; a number: fixed. */
  scaleChoice: ScaleChoice = 'auto';

  private readonly opts: GpuAppOptions<R>;
  private readonly governor = new RenderScaleGovernor();
  private context: GPUCanvasContext | null = null;
  private offscreen: GPUTexture | null = null;
  private looping = false;
  private raf = 0;
  /** Timestamps (ms) of the last animation frame and the last one drawn; null: none since the loop started. */
  private last: number | null = null;
  private drawn: number | null = null;
  /** When each displayed frame the GPU has not finished was submitted (ms), oldest first. */
  private unfinished: number[] = [];
  /** Single steps asked for while paused. */
  private stepsAsked = 0;
  private samplesSeen = 0;
  private fpsStart = 0;
  private fpsFrames = 0;
  private busy = false;
  private disposed = false;
  private sizer: CanvasSizer | null = null;
  private readyWaiters: (() => void)[] = [];
  private losses: number[] = [];

  constructor(opts: GpuAppOptions<R>) {
    this.opts = opts;
    if (opts.offscreen) {
      opts.canvas.width = opts.offscreen.width;
      opts.canvas.height = opts.offscreen.height;
    }
  }

  get harness(): boolean {
    return Boolean(this.opts.offscreen);
  }

  get width(): number {
    return this.opts.canvas.width;
  }

  get height(): number {
    return this.opts.canvas.height;
  }

  /** Share of the canvas's own resolution (per axis) that is drawn. */
  get renderScale(): number {
    if (this.harness) return 1;
    return this.scaleChoice === 'auto' ? this.governor.scale : this.scaleChoice;
  }

  /** Fix the render scale, or leave it to the governor; remembered per page. */
  setRenderScale(choice: ScaleChoice): void {
    if (choice === this.scaleChoice) return;
    this.scaleChoice = choice;
    if (this.opts.tiers) saveScaleChoice(this.opts.tiers.page, choice);
    this.governor.reset();
    this.scaleChanged();
  }

  /** Run one simulation frame at the next displayed frame (while paused). */
  stepOnce(): void {
    this.stepsAsked++;
  }

  /** Acquire the first device and start. Failures land in state 'failed', not a throw. */
  async start(): Promise<void> {
    document.addEventListener('visibilitychange', this.onVisibility);
    try {
      if (!navigator.gpu) {
        throw new Error(
          'This browser does not expose WebGPU (navigator.gpu is missing). ' +
            'Use a recent Chrome/Edge, or enable WebGPU in your browser.',
        );
      }
      if (!this.opts.offscreen) {
        this.context = getWebGPUContext(this.opts.canvas);
        this.format = this.opts.hdr ? 'rgba16float' : navigator.gpu.getPreferredCanvasFormat();
        if (this.opts.tiers) this.scaleChoice = readScaleChoice(this.opts.tiers.page);
        if (this.opts.container) {
          this.sizer = createCanvasSizer({
            container: this.opts.container,
            canvas: this.opts.canvas,
            scale: () => this.renderScale,
            maxTexture: () => this.gpu?.device.limits.maxTextureDimension2D,
            onLayout: () => this.governor.reset(),
          });
        }
      }
      await this.acquire(false);
    } catch (e) {
      console.error(`[${this.opts.label}]`, e);
      this.setState('failed', errorText(e));
    }
  }

  /** Rebuild on a new device: after an uncaptured error, a failed start, or on request. */
  restart(): void {
    this.losses = [];
    const device = this.gpu?.device;
    if (device && this.state !== 'failed') {
      // The `lost` handler sees a current device and runs `recover`.
      device.destroy();
    } else {
      void this.recover('restart requested');
    }
  }

  /** Resolves with the resources once device `generation` ≥ `n` is ready (1 = first start). */
  whenGeneration(n: number): Promise<R> {
    if (this.generation >= n && this.resources) return Promise.resolve(this.resources);
    return new Promise((resolve) => {
      const check = () => {
        if (this.generation >= n && this.resources) resolve(this.resources);
        else this.readyWaiters.push(check);
      };
      this.readyWaiters.push(check);
    });
  }

  /**
   * Test hook: destroy the device as a driver reset would and wait for the
   * rebuilt resources (the same path as a real loss).
   */
  async loseDevice(): Promise<R> {
    const next = this.generation + 1;
    this.gpu?.device.destroy();
    return this.whenGeneration(next);
  }

  /**
   * Harness: run `frames` simulation frames, `perDraw` for each displayed
   * frame (as a slow display would), then wait for the GPU. While paused, only draw.
   */
  async run(frames: number, dt = 1 / 60, perDraw = 1): Promise<void> {
    for (let done = 0, sinceWait = 0; done < frames; done += perDraw) {
      if (!this.resources || !this.gpu) return;
      const steps = Math.min(perDraw, frames - done);
      this.renderFrame(steps * this.stepsDue(null), dt);
      sinceWait += steps;
      if (sinceWait >= 8) {
        await this.gpu.device.queue.onSubmittedWorkDone();
        sinceWait = 0;
      }
    }
    await this.gpu?.device.queue.onSubmittedWorkDone();
  }

  /** Harness: the last offscreen frame as a PNG data URL. */
  async snapshot(): Promise<string> {
    if (!this.gpu || !this.offscreen) throw new Error('snapshot needs an offscreen GpuApp with a device');
    return textureToPngDataUrl(this.gpu.device, this.offscreen);
  }

  /** Stop for good and release everything (page unload). */
  dispose(): void {
    this.disposed = true;
    this.stopLoop();
    this.sizer?.dispose();
    document.removeEventListener('visibilitychange', this.onVisibility);
    this.releaseResources();
    this.gpu?.device.destroy();
    this.gpu = null;
  }

  // --- device lifecycle --------------------------------------------------------

  private async acquire(recovered: boolean): Promise<void> {
    if (!recovered) this.setState('starting', 'Starting WebGPU…');
    const { gpu, bench } = await this.requestDevice(recovered);
    const device = gpu.device;
    let lost = false;
    device.lost.then((info) => {
      lost = true;
      // Not current: released already, or lost while a recovery was building
      // on it (that recovery sees `lost` and tries again).
      if (this.disposed || this.gpu?.device !== device || this.busy) return;
      const why = info.message ? `${info.reason}: ${info.message}` : info.reason;
      const now = performance.now();
      this.losses = [...this.losses.filter((t) => now - t < LOSS_WINDOW_MS), now];
      if (this.losses.length >= MAX_LOSSES) {
        console.error(`[${this.opts.label}] GPU device lost (${why}), ${this.losses.length} times in a row; giving up`);
        this.stopLoop();
        this.releaseResources();
        this.gpu = null;
        this.setState('failed', `The GPU device was lost ${this.losses.length} times within ` +
          `${LOSS_WINDOW_MS / 1000} s (last: ${why}); not retrying automatically.`);
        return;
      }
      console.warn(`[${this.opts.label}] GPU device lost (${why}); recovering`);
      void this.recover(`GPU device lost (${why})`);
    });
    device.addEventListener('uncapturederror', (ev: GPUUncapturedErrorEvent) => {
      if (this.gpu?.device !== device) return;
      this.onUncapturedError(ev.error);
    });

    this.gpu = gpu;
    if (this.opts.offscreen) {
      this.offscreen = device.createTexture({
        label: `${this.opts.label} offscreen`,
        size: [this.opts.offscreen.width, this.opts.offscreen.height],
        format: this.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
    } else {
      // This device's texture limit may differ from the last one's.
      this.sizer?.invalidate();
      this.sizer?.apply();
      this.configureCanvas();
    }
    if (gpu.timestampQuery && this.opts.spans?.length) {
      this.profiler = new GpuProfiler(device, this.opts.spans);
    }
    this.unfinished = [];
    this.samplesSeen = 0;
    this.stepsAsked = 0;
    this.governor.reset();
    let resources: R;
    try {
      if (this.tierInfo) this.opts.tiers?.apply(this.tierInfo.tier);
      resources = await this.opts.build(gpu, this.format);
      if (bench) resources = await this.benchmarkTiers(gpu, resources);
    } catch (e) {
      // Lost mid-build with a recovery already under way: it owns the state.
      if (this.gpu !== gpu) return;
      this.releaseResources();
      this.gpu = null;
      device.destroy();
      throw e;
    }
    if (this.gpu !== gpu) {
      // Lost during `build`; the recovery that started then owns the state.
      this.opts.destroy?.(resources);
      return;
    }
    if (lost) {
      // Lost during a recovery's `build`: let its retry loop try again.
      this.opts.destroy?.(resources);
      this.releaseResources();
      this.gpu = null;
      throw new Error('GPU device lost while rebuilding');
    }
    // From here a loss of this device starts a new recovery.
    this.busy = false;
    this.resources = resources;
    this.generation++;
    this.opts.onReady?.(resources, gpu, recovered);
    for (const resolve of this.readyWaiters.splice(0)) resolve();
    this.setState('idle', '');
    this.startLoop();
  }

  /** The device for this start or recovery, and whether to benchmark its tier. */
  private async requestDevice(recovered: boolean): Promise<{ gpu: GpuContext; bench: boolean }> {
    const t = this.opts.tiers;
    if (!t) {
      const gpu = await (this.opts.requestDevice?.(null) ??
        requestGpuDeviceWithLimits(this.opts.limits?.() ?? {}, this.opts.checkAdapter));
      return { gpu, bench: false };
    }
    const settings = readTierSettings(t.page, location.search, !this.harness);
    // A recovery keeps the tier it had; a harness stays deterministic (no
    // adapter-class ceiling, no benchmark) unless `?gpu` / `?bench` ask for them.
    const keep = recovered ? this.tierInfo?.tier ?? null : null;
    const plan: { source: TierInfo['source']; bench: boolean } = { source: 'auto', bench: false };
    const req: TierRequest = {
      needs: t.needs,
      compat: t.compat ?? false,
      f16: settings.f16 ?? t.f16 ?? false,
      optional: t.features ?? [],
      profile: settings.profile,
      start: (caps) => {
        if (keep) {
          plan.source = 'recovered';
          return { tier: keep, heuristics: false };
        }
        if (settings.chosen) {
          plan.source = 'chosen';
          return { tier: settings.chosen, heuristics: false };
        }
        const recalled = this.harness || settings.bench === true ? null : recalledBenchmark(t.page, caps.label);
        if (recalled) {
          plan.source = 'remembered';
          return { tier: recalled, heuristics: false };
        }
        plan.bench = settings.bench ?? !this.harness;
        return { tier: 'high', heuristics: !this.harness || settings.profile !== null };
      },
    };
    const gpu = await (this.opts.requestDevice?.(req) ?? requestTieredDevice(req));
    const tiered = gpu as Partial<TieredGpuContext>;
    this.tierInfo = {
      tier: tiered.tier ?? 'high',
      source: plan.source,
      notes: tiered.tierNotes ?? [],
      benchmarks: [],
      adapter: tiered.caps?.label ?? '',
      featureLevel: gpu.featureLevel ?? 'core',
      profile: settings.profile ? settings.profileName : null,
      shaderF16: Boolean(gpu.shaderF16),
    };
    if (this.tierInfo.notes.length) console.warn(`[${this.opts.label}] quality tier ${this.tierInfo.tier}: ${this.tierInfo.notes.join('; ')}`);
    return { gpu, bench: plan.bench };
  }

  /**
   * Time a few frames at the current tier; while over budget, rebuild one tier
   * lower on the same device (its limits cover every lower tier). The tier it
   * settles on is remembered for this adapter.
   */
  private async benchmarkTiers(gpu: GpuContext, resources: R): Promise<R> {
    const info = this.tierInfo;
    const t = this.opts.tiers;
    if (!info || !t) return resources;
    let r = resources;
    for (;;) {
      const result = await this.benchmark(gpu, r);
      info.benchmarks.push({ tier: info.tier, result });
      const next = benchmarkVerdict(info.tier, result);
      if (!next || this.gpu !== gpu) break;
      console.warn(`[${this.opts.label}] benchmark at ${info.tier}: ${result.msPerFrame.toFixed(1)} ms/frame (${result.source}), over budget; trying ${next}`);
      info.notes.push(`not ${info.tier}: ${result.msPerFrame.toFixed(1)} ms per frame (${result.source}) at startup`);
      this.opts.destroy?.(r);
      info.tier = next;
      t.apply(next);
      r = await this.opts.build(gpu, this.format);
    }
    if (info.adapter && !this.harness) rememberBenchmark(t.page, info.adapter, info.tier);
    return r;
  }

  /** GPU ms per frame (timestamp queries over the app's spans) or wall-clock ms per frame. */
  private async benchmark(gpu: GpuContext, r: R): Promise<BenchmarkResult> {
    const spans = this.opts.spans ?? [];
    const profiler = gpu.timestampQuery && spans.length ? new GpuProfiler(gpu.device, spans, 1) : null;
    const gpuMs: number[] = [];
    const wallMs: number[] = [];
    const steps = this.opts.sim ? 1 : 0;
    this.opts.sim?.prepareBenchmark?.(r);
    try {
      for (let i = 0; i < BENCH_WARM + BENCH_FRAMES && this.gpu === gpu; i++) {
        if (profiler) profiler.latest = null;
        const t0 = performance.now();
        this.encodeFrame(gpu, r, steps, 1 / 60, profiler, true);
        await gpu.device.queue.onSubmittedWorkDone();
        const wall = performance.now() - t0;
        await profiler?.settle();
        if (i < BENCH_WARM) continue;
        wallMs.push(wall);
        const times = profiler?.latest;
        if (times) gpuMs.push(Object.values(times).reduce((a, b) => a + b, 0));
      }
    } finally {
      profiler?.destroy();
    }
    // Some drivers report zero (or coarsely quantized) timestamps: then the wall clock decides.
    const ts = median(gpuMs);
    if (gpuMs.length === wallMs.length && ts > 0) return { msPerFrame: ts, source: 'timestamp', frames: gpuMs.length };
    return { msPerFrame: median(wallMs), source: 'wall', frames: wallMs.length };
  }

  /**
   * Switch tier from the page's menu: 'auto' forgets the stored choice and the
   * remembered benchmark and chooses again. Always on a new device (a better
   * tier may need higher limits); the app restarts from t = 0.
   */
  async setTier(choice: Tier | 'auto'): Promise<void> {
    const t = this.opts.tiers;
    if (!t || this.disposed || this.busy) return;
    saveTierChoice(t.page, choice);
    this.busy = true;
    this.stopLoop();
    this.setState('starting', choice === 'auto' ? 'Choosing a quality tier…' : `Switching to the ${choice} tier…`);
    this.releaseResources();
    const old = this.gpu;
    this.gpu = null;
    this.tierInfo = null;
    old?.device.destroy();
    this.losses = [];
    try {
      await this.acquire(false);
    } catch (e) {
      this.busy = false;
      console.error(`[${this.opts.label}]`, e);
      this.setState('failed', errorText(e));
    }
  }

  private async recover(reason: string): Promise<void> {
    if (this.disposed || this.busy) return;
    this.busy = true;
    this.stopLoop();
    this.setState('recovering', `${reason}. Rebuilding on a new device…`);
    this.releaseResources();
    this.gpu = null;
    let lastError: unknown = null;
    for (let attempt = 0; attempt < RECOVERY_ATTEMPTS && !this.disposed; attempt++) {
      if (attempt > 0) await sleep(RECOVERY_DELAY_MS * 2 ** (attempt - 1));
      try {
        await this.acquire(true); // clears `busy` once the new device is ready
        return;
      } catch (e) {
        lastError = e;
        console.warn(`[${this.opts.label}] recovery attempt ${attempt + 1} failed:`, e);
      }
    }
    this.busy = false;
    this.setState('failed', `Could not get a new GPU device: ${errorText(lastError)}`);
  }

  private onUncapturedError(error: GPUError): void {
    const kind: GpuErrorKind =
      error instanceof GPUOutOfMemoryError ? 'out-of-memory' :
        error instanceof GPUValidationError ? 'validation' : 'internal';
    console.error(`[${this.opts.label}] WebGPU ${kind} error:`, error.message);
    if ((this.opts.onGpuError?.(kind, error.message) ?? 'stop') === 'continue') return;
    this.stopLoop();
    this.setState('stopped', `GPU ${kind} error: ${error.message}`);
  }

  private releaseResources(): void {
    const r = this.resources;
    this.resources = null;
    if (r) {
      try {
        this.opts.destroy?.(r);
      } catch (e) {
        console.warn(`[${this.opts.label}] destroy failed`, e);
      }
    }
    this.profiler?.destroy();
    this.profiler = null;
    this.offscreen?.destroy();
    this.offscreen = null;
  }

  private configureCanvas(): void {
    if (!this.context || !this.gpu) return;
    configureWebGPUCanvas(this.context, this.gpu.device, this.format, this.opts.hdr ? 'extended' : 'standard');
    this.extendedRange = Boolean(this.opts.hdr) && canvasToneMapping(this.context) === 'extended';
  }

  private setState(state: GpuAppState, message: string): void {
    this.state = state;
    this.opts.onState?.(state, message);
  }

  // --- frames ------------------------------------------------------------------

  /**
   * Simulation frames for a displayed frame `elapsed` seconds after the last
   * one; null (harness): one per displayed frame.
   */
  private stepsDue(elapsed: number | null): number {
    const sim = this.opts.sim;
    if (!sim) return 0;
    const state = sim.state();
    if (state === 'running') {
      this.stepsAsked = 0;
      return elapsed === null ? 1 : this.clock.advance(elapsed, sim.frameSeconds());
    }
    this.clock.rest();
    if (state === 'held' || this.stepsAsked === 0) return 0;
    this.stepsAsked--;
    return 1;
  }

  private renderFrame(steps: number, dt: number): void {
    const gpu = this.gpu;
    const r = this.resources;
    if (!gpu || !r) return;
    if (this.encodeFrame(gpu, r, steps, dt, this.profiler, false)) this.opts.afterSubmit?.(r);
  }

  /** Record and submit `steps` simulation frames and one displayed frame; false when there is no target. */
  private encodeFrame(
    gpu: GpuContext, r: R, steps: number, dt: number, profiler: GpuProfiler | null, benchmark: boolean,
  ): boolean {
    const target = this.offscreen ?? this.context?.getCurrentTexture();
    if (!target) return false;
    const { device } = gpu;
    const { width, height } = this;
    const sim = this.opts.sim;
    profiler?.beginFrame(steps, steps > 0 || sim?.state() !== 'running');
    if (sim) {
      for (let i = 0; i < steps; i++) {
        const enc = device.createCommandEncoder({ label: `${this.opts.label} simulation frame` });
        const timing = spanPart(profiler?.span(sim.span), i === 0, i === steps - 1);
        sim.record(r, { enc, width, height, timing, benchmark });
        device.queue.submit([enc.finish()]);
      }
    }
    const enc = device.createCommandEncoder({ label: `${this.opts.label} frame` });
    this.opts.frame(r, {
      enc, view: target.createView(), width, height, dt, steps, timing: (span) => profiler?.span(span),
    });
    profiler?.endFrame(enc);
    device.queue.submit([enc.finish()]);
    profiler?.poll();
    return true;
  }

  /** `now`: the animation frame's vsync timestamp (ms), steadier than the time this callback runs. */
  private readonly tick = (now: number): void => {
    if (!this.looping) return;
    if (this.unfinished.length >= 2 && now - this.unfinished[0]! > GPU_LAG_MS) {
      // Not a frame: the time counts toward the next one.
      this.raf = requestAnimationFrame(this.tick);
      return;
    }
    const elapsed = this.last === null ? 0 : Math.max(0, now - this.last);
    this.last = now;
    if (elapsed > 0) this.stats.frameMs = this.stats.frameMs * 0.9 + elapsed * 0.1;
    const steps = this.stepsDue(elapsed / 1000);
    const sinceDrawn = this.drawn === null ? Infinity : now - this.drawn;
    if (steps > 0 || sinceDrawn >= (this.opts.redrawMs ?? 0)) {
      this.drawn = now;
      // Resizing clears the canvas, so it comes before drawing, never after.
      this.sizer?.apply();
      this.renderFrame(steps, Math.min(0.05, Number.isFinite(sinceDrawn) ? sinceDrawn / 1000 : 0));
      this.trackSubmit(now);
      this.fpsFrames++;
      if (this.resources) this.opts.afterFrame?.(this.resources, this.stats);
    }
    if (now - this.fpsStart > 500) {
      this.stats.fps = (this.fpsFrames * 1000) / (now - this.fpsStart);
      this.fpsFrames = 0;
      this.fpsStart = now;
    }
    if (elapsed > 0) this.governScale(elapsed);
    if (this.looping) this.raf = requestAnimationFrame(this.tick);
  };

  private trackSubmit(now: number): void {
    const queued = this.unfinished; // a new device starts a new list
    queued.push(now);
    const done = () => { queued.shift(); };
    this.gpu?.device.queue.onSubmittedWorkDone().then(done, done);
  }

  /** Let the governor see this frame: a new profiler sample or, without timestamps, the frame's interval. */
  private governScale(elapsedMs: number): void {
    if (this.scaleChoice !== 'auto' || this.opts.holdRenderScale?.()) return;
    const p = this.profiler;
    let changed: boolean;
    // Some drivers report only zeros: then the interval has to do.
    if (p && (!p.latest || Object.values(p.latest).some((ms) => ms > 0))) {
      if (!p.latest || p.samples === this.samplesSeen) return;
      this.samplesSeen = p.samples;
      changed = this.governor.sample(this.frameCost(p.latest, p.latestSteps));
    } else {
      changed = this.governor.frame(elapsedMs);
    }
    if (changed) this.scaleChanged();
  }

  /**
   * A sampled frame's cost at 60 fps. A slower display runs several simulation
   * frames per displayed frame; counting them all would blame the resolution
   * for work that goes away once frames are fast again.
   */
  private frameCost(spans: SpanTimes, steps: number): FrameCost {
    const sim = this.opts.sim;
    const pixel = this.opts.pixelSpans ?? [];
    const cost: FrameCost = { pixelMs: 0, otherMs: 0 };
    for (const [name, ms] of Object.entries(spans)) {
      if (pixel.includes(name)) cost.pixelMs += ms;
      else if (sim && name === sim.span) cost.otherMs += (ms / Math.max(1, steps)) * (this.clock.speed / (60 * sim.frameSeconds()));
      else cost.otherMs += ms;
    }
    return cost;
  }

  private scaleChanged(): void {
    this.sizer?.invalidate();
    this.opts.onRenderScale?.();
  }

  private startLoop(): void {
    if (this.looping || this.opts.offscreen || document.hidden || !this.resources) return;
    if (this.state !== 'idle') return;
    this.looping = true;
    this.last = this.drawn = null;
    this.clock.rest();
    this.fpsStart = performance.now();
    this.fpsFrames = 0;
    this.raf = requestAnimationFrame(this.tick);
    this.setState('running', '');
  }

  private stopLoop(): void {
    if (!this.looping) return;
    this.looping = false;
    cancelAnimationFrame(this.raf);
    if (this.state === 'running') this.setState('idle', '');
  }

  private readonly onVisibility = (): void => {
    if (document.hidden) this.stopLoop();
    else this.startLoop();
  };
}
