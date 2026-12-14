import { requestGpuDeviceWithLimits, type GpuContext, type NumericLimit } from './device';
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
 * - **Device**: adapter + device with explicit limits (`requestGpuDeviceWithLimits`).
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
  /** Limits to request; called again on every recovery. */
  limits: () => Partial<Record<NumericLimit, number>>;
  /** Check the adapter (e.g. buffer sizes) before a device is created. */
  checkAdapter?: (limits: GPUSupportedLimits) => void;
  /** Override the device request (default: `requestGpuDeviceWithLimits(limits(), checkAdapter)`). */
  requestDevice?: () => Promise<GpuContext>;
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
    const gpu = await (this.opts.requestDevice?.() ??
      requestGpuDeviceWithLimits(this.opts.limits(), this.opts.checkAdapter));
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
      resources = await this.opts.build(gpu, this.format);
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
    const target = this.offscreen ?? this.context?.getCurrentTexture();
    if (!target) return;
    const enc = gpu.device.createCommandEncoder({ label: `${this.opts.label} frame` });
    const profiler = this.profiler;
    profiler?.beginFrame();
    this.opts.frame(r, {
      enc,
      view: target.createView(),
      width: this.width,
      height: this.height,
      dt,
      timing: (span) => profiler?.span(span),
    });
    profiler?.endFrame(enc);
    gpu.device.queue.submit([enc.finish()]);
    profiler?.poll();
    this.opts.afterSubmit?.(r);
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
