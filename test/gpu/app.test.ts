import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { GpuApp, type GpuAppOptions, type GpuAppState } from '../../src/gpu/app';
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
  readonly queue = { submit: vi.fn(), onSubmittedWorkDone: () => Promise.resolve() };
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
