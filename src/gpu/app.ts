import {
  requestGpuDeviceWithLimits, requestTieredDevice,
  type GpuContext, type NumericLimit, type TierRequest, type TieredGpuContext,
} from './device';
import {
  benchmarkVerdict, median,
  type AdapterCaps, type BenchmarkResult, type FeatureLevel, type Tier, type TierNeeds,
} from './tiers';
import { readTierSettings, recalledBenchmark, rememberBenchmark, saveTierChoice } from './tierSettings';
import { canvasToneMapping, configureWebGPUCanvas, getWebGPUContext } from './canvas';
import { setupCanvasResize } from './canvasSize';
import { GpuProfiler, type PassTiming } from './profiler';
import { textureToPngDataUrl } from './readback';

/**
 * One WebGPU app: device, render target, frame loop and recovery.
 *
 * The slice (`src/main.ts`) and the yard volume (`src/volume/main.ts`) each
 * build one `GpuApp` and supply what is theirs: the limits they need, a
 * `build` that creates every GPU resource from the app's CPU-side state, and a
 * `frame` that records one frame into the encoder it is given. Everything else
 * lives here:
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
 * - **Frame loop**: `requestAnimationFrame`, stopped while the tab is hidden;
 *   in harness mode frames run only through `run(frames)`.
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

export interface FrameContext {
  enc: GPUCommandEncoder;
  /** This frame's color target. */
  view: GPUTextureView;
  width: number;
  height: number;
  /** Seconds since the previous frame (clamped to 50 ms), or the harness step. */
  dt: number;
  /** Timestamp slots for a profiler span in a sampled frame, else undefined. */
  timing: (span: string) => PassTiming | undefined;
  /**
   * A startup benchmark frame (before `onReady`): step and draw as usual, but
   * skip what records the run (replay, instruments); the app resets after.
   */
  benchmark: boolean;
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
  /** Create every GPU resource on `gpu.device`. Called at start and after each recovery. */
  build: (gpu: GpuContext, format: GPUTextureFormat) => Promise<R>;
  /** Release `build`'s resources (the device may already be lost). */
  destroy?: (resources: R) => void;
  /** After `build`: reset the sim, sync the UI. `recovered` is true after a device loss. */
  onReady?: (resources: R, gpu: GpuContext, recovered: boolean) => void;
  /** Record one frame into `f.enc`; the app submits it. */
  frame: (resources: R, f: FrameContext) => void;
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

  private readonly opts: GpuAppOptions<R>;
  private context: GPUCanvasContext | null = null;
  private offscreen: GPUTexture | null = null;
  private looping = false;
  private raf = 0;
  private last = 0;
  private fpsStart = 0;
  private fpsFrames = 0;
  private busy = false;
  private disposed = false;
  private cleanupResize: (() => void) | null = null;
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
        if (this.opts.container) {
          this.cleanupResize = setupCanvasResize({
            container: this.opts.container,
            canvases: [this.opts.canvas],
            onResize: () => this.configureCanvas(),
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

  /** Harness: record and submit `frames` frames of `dt` seconds, then wait for the GPU. */
  async run(frames: number, dt = 1 / 60): Promise<void> {
    for (let i = 0; i < frames; i++) {
      if (!this.resources || !this.gpu) return;
      this.renderFrame(dt);
      if (i % 8 === 7) await this.gpu.device.queue.onSubmittedWorkDone();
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
    this.cleanupResize?.();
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
      this.configureCanvas();
    }
    if (gpu.timestampQuery && this.opts.spans?.length) {
      this.profiler = new GpuProfiler(device, this.opts.spans);
    }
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
    try {
      for (let i = 0; i < BENCH_WARM + BENCH_FRAMES && this.gpu === gpu; i++) {
        if (profiler) profiler.latest = null;
        const t0 = performance.now();
        this.encodeFrame(gpu, r, 1 / 60, profiler, true);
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

  private renderFrame(dt: number): void {
    const gpu = this.gpu;
    const r = this.resources;
    if (!gpu || !r) return;
    if (this.encodeFrame(gpu, r, dt, this.profiler, false)) this.opts.afterSubmit?.(r);
  }

  /** Record and submit one frame; false when there is no target. */
  private encodeFrame(gpu: GpuContext, r: R, dt: number, profiler: GpuProfiler | null, benchmark: boolean): boolean {
    const target = this.offscreen ?? this.context?.getCurrentTexture();
    if (!target) return false;
    const enc = gpu.device.createCommandEncoder({ label: `${this.opts.label} frame` });
    profiler?.beginFrame();
    this.opts.frame(r, {
      enc,
      view: target.createView(),
      width: this.width,
      height: this.height,
      dt,
      timing: (span) => profiler?.span(span),
      benchmark,
    });
    profiler?.endFrame(enc);
    gpu.device.queue.submit([enc.finish()]);
    profiler?.poll();
    return true;
  }

  private readonly tick = (): void => {
    if (!this.looping) return;
    const now = performance.now();
    const elapsed = now - this.last;
    this.last = now;
    this.stats.frameMs = this.stats.frameMs * 0.9 + elapsed * 0.1;
    this.renderFrame(Math.min(0.05, elapsed / 1000));
    this.fpsFrames++;
    if (now - this.fpsStart > 500) {
      this.stats.fps = (this.fpsFrames * 1000) / (now - this.fpsStart);
      this.fpsFrames = 0;
      this.fpsStart = now;
    }
    if (this.resources) this.opts.afterFrame?.(this.resources, this.stats);
    if (this.looping) this.raf = requestAnimationFrame(this.tick);
  };

  private startLoop(): void {
    if (this.looping || this.opts.offscreen || document.hidden || !this.resources) return;
    if (this.state !== 'idle') return;
    this.looping = true;
    this.last = this.fpsStart = performance.now();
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
