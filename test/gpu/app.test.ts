import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { GpuApp, type GpuAppOptions, type GpuAppState, type SimOptions, type SimState, type StepContext } from '../../src/gpu/app';
import type { GpuContext } from '../../src/gpu/device';

/**
 * GpuApp's device lifecycle against a fake device: start, loss → rebuild on a
 * new device, retry with backoff, give up after repeated losses, uncaptured
 * errors, restart and dispose. Offscreen mode, so no canvas or frame loop.
 */

class FakeValidationError { constructor(readonly message: string) {} }
class FakeOutOfMemoryError { constructor(readonly message: string) {} }

let nextId = 0;

class FakeDevice {
  readonly id = ++nextId;
  destroyed = false;
  readonly lost: Promise<{ reason: string; message: string }>;
  readonly queue = { submit: vi.fn(), onSubmittedWorkDone: (): Promise<void> => Promise.resolve() };
  private resolveLost!: (info: { reason: string; message: string }) => void;
  private readonly errorListeners: ((ev: { error: unknown }) => void)[] = [];

  constructor() {
    this.lost = new Promise((resolve) => { this.resolveLost = resolve; });
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.resolveLost({ reason: 'destroyed', message: 'Device was destroyed.' });
  }

  /** A loss the app did not ask for (driver reset, GPU process crash). */
  crash(): void {
    this.resolveLost({ reason: 'unknown', message: 'GPU process exited' });
  }

  addEventListener(type: string, fn: (ev: { error: unknown }) => void): void {
    if (type === 'uncapturederror') this.errorListeners.push(fn);
  }

  emitError(error: unknown): void {
    for (const fn of this.errorListeners) fn({ error });
  }

  createTexture() {
    return { width: 4, height: 4, destroy: vi.fn(), createView: () => ({}) };
  }

  createCommandEncoder() {
    return { finish: () => ({}) };
  }
}

interface Res { device: FakeDevice; destroyed: boolean }

const tick = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

async function until(cond: () => boolean, ms = 5000): Promise<void> {
  const t0 = Date.now();
  while (!cond()) {
    if (Date.now() - t0 > ms) throw new Error('timed out');
    await tick();
  }
}

function setup(overrides: Partial<GpuAppOptions<Res>> = {}) {
  const devices: FakeDevice[] = [];
  const states: [GpuAppState, string][] = [];
  const ready: boolean[] = [];
  let failNext = 0;
  const build = vi.fn(async (gpu: GpuContext): Promise<Res> => ({
    device: gpu.device as unknown as FakeDevice,
    destroyed: false,
  }));
  const destroy = vi.fn((r: Res) => { r.destroyed = true; });
  const frame = vi.fn();
  const app = new GpuApp<Res>({
    label: 'test',
    canvas: { width: 0, height: 0 } as HTMLCanvasElement,
    offscreen: { width: 4, height: 4 },
    limits: () => ({}),
    requestDevice: async () => {
      if (failNext > 0) {
        failNext--;
        throw new Error('No WebGPU adapter available on this machine.');
      }
      const device = new FakeDevice();
      devices.push(device);
      return { adapter: {} as GPUAdapter, device: device as unknown as GPUDevice, timestampQuery: false };
    },
    build,
    destroy,
    frame,
    onReady: (_r, _gpu, recovered) => ready.push(recovered),
    onState: (state, message) => states.push([state, message]),
    ...overrides,
  });
  return {
    app, devices, states, ready, build, destroy, frame,
    failRequests: (n: number) => { failNext = n; },
    current: () => devices[devices.length - 1]!,
  };
}

beforeEach(() => {
  vi.stubGlobal('navigator', { gpu: {} });
  vi.stubGlobal('document', { hidden: false, addEventListener: () => {}, removeEventListener: () => {} });
  vi.stubGlobal('GPUTextureUsage', { RENDER_ATTACHMENT: 16, COPY_SRC: 1 });
  vi.stubGlobal('GPUValidationError', FakeValidationError);
  vi.stubGlobal('GPUOutOfMemoryError', FakeOutOfMemoryError);
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  vi.spyOn(console, 'error').mockImplementation(() => {});
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('GpuApp', () => {
  it('starts: one device, one build, idle offscreen', async () => {
    const t = setup();
    await t.app.start();
    expect(t.app.state).toBe('idle');
    expect(t.app.generation).toBe(1);
    expect(t.build).toHaveBeenCalledTimes(1);
    expect(t.ready).toEqual([false]);
    expect(t.states.map(([s]) => s)).toEqual(['starting', 'idle']);
  });

  it('fails without navigator.gpu instead of throwing', async () => {
    vi.stubGlobal('navigator', {});
    const t = setup();
    await t.app.start();
    expect(t.app.state).toBe('failed');
    expect(t.states.at(-1)?.[1]).toMatch(/navigator\.gpu is missing/);
  });

  it('rebuilds on a new device after a loss, without a reload', async () => {
    const t = setup();
    await t.app.start();
    const first = t.app.resources!;
    const rebuilt = await t.app.loseDevice();
    expect(t.app.generation).toBe(2);
    expect(t.devices).toHaveLength(2);
    expect(rebuilt.device).toBe(t.devices[1]);
    expect(first.destroyed).toBe(true);
    expect(t.destroy).toHaveBeenCalledTimes(1);
    expect(t.ready).toEqual([false, true]);
    expect(t.app.state).toBe('idle');
    expect(t.states.map(([s]) => s)).toContain('recovering');
  });

  it('recovers from a loss it did not cause', async () => {
    const t = setup();
    await t.app.start();
    t.current().crash();
    await until(() => t.app.generation === 2);
    expect(t.app.state).toBe('idle');
    expect(t.states.find(([s]) => s === 'recovering')?.[1]).toMatch(/GPU process exited/);
  });

  it('retries the device request with backoff', async () => {
    const t = setup();
    await t.app.start();
    t.failRequests(2);
    await t.app.loseDevice();
    expect(t.app.generation).toBe(2);
    expect(t.devices).toHaveLength(2);
  });

  it('frames after recovery go to the new device', async () => {
    const t = setup();
    await t.app.start();
    await t.app.run(3);
    await t.app.loseDevice();
    await t.app.run(2);
    expect(t.frame).toHaveBeenCalledTimes(5);
    expect(t.devices[0]!.queue.submit).toHaveBeenCalledTimes(3);
    expect(t.devices[1]!.queue.submit).toHaveBeenCalledTimes(2);
  });

  it('gives up after repeated losses, and restart() starts over', async () => {
    const t = setup();
    await t.app.start();
    await t.app.loseDevice();
    await t.app.loseDevice();
    t.current().crash();
    await until(() => t.app.state === 'failed');
    expect(t.app.resources).toBeNull();
    expect(t.states.at(-1)?.[1]).toMatch(/lost 3 times/);
    t.app.restart();
    await until(() => t.app.state === 'idle');
    expect(t.app.generation).toBe(4);
  });

  it('stops on an uncaptured validation error; restart() rebuilds', async () => {
    const onGpuError = vi.fn(() => 'stop' as const);
    const t = setup({ onGpuError });
    await t.app.start();
    t.current().emitError(new FakeValidationError('bad binding'));
    expect(onGpuError).toHaveBeenCalledWith('validation', 'bad binding');
    expect(t.app.state).toBe('stopped');
    expect(t.states.at(-1)?.[1]).toMatch(/validation error: bad binding/);
    t.app.restart();
    await until(() => t.app.generation === 2);
    expect(t.app.state).toBe('idle');
  });

  it("keeps running when onGpuError returns 'continue'", async () => {
    const t = setup({ onGpuError: () => 'continue' });
    await t.app.start();
    t.current().emitError(new FakeOutOfMemoryError('oom'));
    expect(t.app.state).toBe('idle');
  });

  it('dispose() destroys the device and does not recover', async () => {
    const t = setup();
    await t.app.start();
    t.app.dispose();
    await tick();
    await tick();
    expect(t.devices[0]!.destroyed).toBe(true);
    expect(t.build).toHaveBeenCalledTimes(1);
    expect(t.destroy).toHaveBeenCalledTimes(1);
  });

  it('a loss during build is retried on another device', async () => {
    let calls = 0;
    const t = setup({
      build: async (gpu) => {
        const device = gpu.device as unknown as FakeDevice;
        // Lose the device being built on during the first recovery.
        if (++calls === 2) device.crash();
        await tick();
        return { device, destroyed: false };
      },
    });
    await t.app.start();
    await t.app.loseDevice();
    expect(t.app.state).toBe('idle');
    expect(t.app.resources?.device).toBe(t.devices[2]);
  });
});

describe('GpuApp quality tiers', () => {
  const caps = {
    featureLevel: 'core' as const, limits: {}, features: new Set<string>(), fallback: false, mobile: false, label: 'fake',
  };

  /** A tiered app on fake devices; each frame "takes" `frameMs` of wall clock. */
  function tiered(search: string, frameMs: number, sim?: SimOptions<Res>) {
    vi.stubGlobal('location', { search });
    let now = 0;
    // The benchmark reads the clock before and after each frame.
    vi.spyOn(performance, 'now').mockImplementation(() => (now += frameMs / 2));
    const applied: string[] = [];
    const devices: FakeDevice[] = [];
    const t = setup({
      ...(sim && { sim }),
      tiers: { page: 'test', needs: () => ({}), apply: (tier) => { applied.push(tier); } },
      requestDevice: async (req) => {
        const start = req!.start(caps);
        const device = new FakeDevice();
        devices.push(device);
        return {
          adapter: {} as GPUAdapter, device: device as unknown as GPUDevice, timestampQuery: false,
          tier: start.tier, tierNotes: [], caps,
        };
      },
    });
    return { ...t, applied, devices };
  }

  it('benchmarks at start and steps down while a frame is over budget, on the same device', async () => {
    const t = tiered('?bench=1', 80);
    await t.app.start();
    expect(t.app.state).toBe('idle');
    expect(t.devices).toHaveLength(1);
    expect(t.applied).toEqual(['high', 'medium', 'low']);
    expect(t.build).toHaveBeenCalledTimes(3);
    expect(t.destroy).toHaveBeenCalledTimes(2);
    expect(t.app.tierInfo?.tier).toBe('low');
    expect(t.app.tierInfo?.benchmarks.map((b) => b.tier)).toEqual(['high', 'medium', 'low']);
    expect(t.app.tierInfo?.benchmarks[0]?.result.source).toBe('wall');
    expect(t.ready).toEqual([false]);
  });

  it('benchmarks a run under way, on frames marked so the app skips what records a run', async () => {
    const calls: string[] = [];
    const t = tiered('?bench=1', 5, {
      state: () => 'running', frameSeconds: () => 1 / 60, span: 'solver',
      prepareBenchmark: () => calls.push('prepare'),
      record: (_r, s) => calls.push(s.benchmark ? 'benchmark' : 'run'),
    });
    await t.app.start();
    expect(calls[0]).toBe('prepare');
    expect(calls.slice(1)).toEqual(new Array(t.frame.mock.calls.length).fill('benchmark'));
  });

  it('keeps the best tier when frames are within budget', async () => {
    const t = tiered('?bench=1', 5);
    await t.app.start();
    expect(t.app.tierInfo?.tier).toBe('high');
    expect(t.build).toHaveBeenCalledTimes(1);
  });

  it('a harness page skips the benchmark; ?tier picks the tier', async () => {
    const t = tiered('?tier=medium', 80);
    await t.app.start();
    expect(t.app.tierInfo).toMatchObject({ tier: 'medium', source: 'chosen', benchmarks: [] });
    expect(t.build).toHaveBeenCalledTimes(1);
  });

  it('a recovery keeps the tier without a new benchmark', async () => {
    const t = tiered('?bench=1', 80);
    await t.app.start();
    t.devices[0]!.crash();
    await until(() => t.app.generation === 2);
    expect(t.app.tierInfo).toMatchObject({ tier: 'low', source: 'recovered', benchmarks: [] });
    expect(t.build).toHaveBeenCalledTimes(4);
    expect(t.ready).toEqual([false, true]);
  });

  it('setTier switches on a new device', async () => {
    const t = tiered('', 80);
    await t.app.start();
    expect(t.app.tierInfo?.tier).toBe('high');
    vi.stubGlobal('location', { search: '?tier=low' });
    await t.app.setTier('low');
    expect(t.devices).toHaveLength(2);
    expect(t.devices[0]!.destroyed).toBe(true);
    expect(t.app.tierInfo?.tier).toBe('low');
    expect(t.app.state).toBe('idle');
  });
});

describe('GpuApp simulation frames', () => {
  /** What reached the queue, in order: `sim` or `draw`, by command buffer. */
  function simulated(state: () => SimState = () => 'running') {
    const log: string[] = [];
    const record = vi.fn((_r: Res, _s: StepContext) => { log.push('sim'); });
    const sim: SimOptions<Res> = { state, frameSeconds: () => 1 / 60, span: 'solver', record };
    const frame = vi.fn(() => { log.push('draw'); });
    return { log, record, sim, frame };
  }

  it('harness: one simulation frame per displayed frame, each in its own submit', async () => {
    const s = simulated();
    const t = setup({ sim: s.sim, frame: s.frame });
    await t.app.start();
    await t.app.run(3);
    expect(s.log).toEqual(['sim', 'draw', 'sim', 'draw', 'sim', 'draw']);
    expect(t.current().queue.submit).toHaveBeenCalledTimes(6);
  });

  it('paused: draws only, and stepOnce() runs exactly one', async () => {
    const s = simulated(() => 'paused');
    const t = setup({ sim: s.sim, frame: s.frame });
    await t.app.start();
    await t.app.run(2);
    t.app.stepOnce();
    await t.app.run(3);
    expect(s.log).toEqual(['draw', 'draw', 'sim', 'draw', 'draw', 'draw']);
  });

  it('a single step waits while the sim is held', async () => {
    let state: SimState = 'held';
    const s = simulated(() => state);
    const t = setup({ sim: s.sim, frame: s.frame });
    await t.app.start();
    t.app.stepOnce();
    await t.app.run(2);
    expect(s.record).not.toHaveBeenCalled();
    state = 'paused';
    await t.app.run(2);
    expect(s.record).toHaveBeenCalledTimes(1);
  });

  /** The live loop on a fake canvas, with the test calling the animation frames. */
  async function live(overrides: Partial<GpuAppOptions<Res>>) {
    let next: FrameRequestCallback | null = null;
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => { next = fn; return 1; });
    vi.stubGlobal('cancelAnimationFrame', () => { next = null; });
    vi.stubGlobal('GPUCanvasContext', class {});
    vi.stubGlobal('navigator', { gpu: { getPreferredCanvasFormat: () => 'bgra8unorm' } });
    const context = { configure: vi.fn(), getCurrentTexture: () => ({ createView: () => ({}) }) };
    const canvas = { width: 800, height: 200, getContext: () => context } as unknown as HTMLCanvasElement;
    const t = setup({ offscreen: null, canvas, ...overrides });
    await t.app.start();
    expect(t.app.state).toBe('running');
    let now = 1000;
    return {
      ...t,
      /** Animation frames at `hz`; `after(ms)` runs after each (what the GPU got done). */
      async play(hz: number, seconds: number, after?: (now: number) => void) {
        for (let i = 0; i < Math.round(hz * seconds); i++) {
          const fn = next;
          next = null;
          fn?.(now += 1000 / hz);
          after?.(now);
          await Promise.resolve(); // let the GPU's "done" callbacks run
        }
      },
    };
  }

  for (const hz of [30, 60, 120, 144]) {
    it(`simulates one second per second on a ${hz} Hz display`, async () => {
      const s = simulated();
      const t = await live({ sim: s.sim, frame: s.frame });
      await t.play(hz, 5);
      expect(s.record.mock.calls.length / 60).toBeCloseTo(5, 0);
      expect(Math.abs(s.record.mock.calls.length - 300)).toBeLessThanOrEqual(3);
      expect(s.frame).toHaveBeenCalledTimes(hz * 5);
    });
  }

  it('redrawMs: a fast display draws only what the sim changed', async () => {
    const s = simulated();
    const t = await live({ sim: s.sim, frame: s.frame, redrawMs: 15 });
    await t.play(144, 5);
    expect(s.frame.mock.calls.length).toBeLessThanOrEqual(s.record.mock.calls.length + 2);
    expect(Math.abs(s.record.mock.calls.length - 300)).toBeLessThanOrEqual(3);
  });

  it('waits for a GPU that is behind instead of queueing more, and says so', async () => {
    const s = simulated();
    const t = await live({ sim: s.sim, frame: s.frame });
    // 100 ms per displayed frame, however many are asked for.
    const waiting: (() => void)[] = [];
    let longest = 0;
    t.current().queue.onSubmittedWorkDone = () => new Promise((resolve) => { waiting.push(resolve); });
    let free = 0;
    await t.play(60, 10, (now) => {
      longest = Math.max(longest, waiting.length);
      if (waiting.length > 0 && now >= free) {
        waiting.shift()!();
        free = now + 100;
      }
    });
    expect(longest).toBeLessThanOrEqual(5);
    expect(s.frame.mock.calls.length).toBeLessThan(120);
    expect(t.app.clock.behind).toBe(true);
  });
});
