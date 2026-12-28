import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  GpuLimitError, requestAdapter, requestGpuDeviceWithLimits, requestTieredDevice, type TierRequest,
} from '../../src/gpu/device';
import {
  COMPAT_DEFAULT_LIMITS, CORE_DEFAULT_LIMITS, GPU_PROFILES, type AdapterCaps, type Tier, type TierNeeds,
} from '../../src/gpu/tiers';
import { sliceNeeds } from '../../src/sim/tiers';
import { DESKTOP_LIMITS, FakeAdapter, FakeGpu, installNavigator } from './fakeGpu';

/**
 * The device-creation contract of src/gpu/device.ts against a fake WebGPU
 * (./fakeGpu.ts): which adapter is asked for, and exactly which limits and
 * features the device request carries. The fake rejects a request for a
 * feature or limit the adapter does not offer, so an unsupported request
 * fails here. Shaders and runtime validation are the browser acceptance's
 * job (`npm run check:gpu`); nothing here simulates them.
 */

afterEach(() => vi.unstubAllGlobals());

const core = () => new FakeAdapter();
const compatOnly = (opts: ConstructorParameters<typeof FakeAdapter>[0] = {}) =>
  new FakeAdapter({ limits: COMPAT_DEFAULT_LIMITS, features: ['timestamp-query'], ...opts });

/** Tier ladder with distinguishable limits so the chosen tier shows in `requiredLimits`. */
const ladder = (t: Tier): TierNeeds => ({
  maxBufferSize: { high: 3_000_000_000, medium: 2_000_000_000, low: 1_000_000_000 }[t],
  maxComputeInvocationsPerWorkgroup: 128,
});

const tieredReq = (over: Partial<TierRequest> = {}): TierRequest => ({
  needs: ladder,
  start: () => ({ tier: 'high', heuristics: false }),
  compat: false,
  f16: false,
  profile: null,
  ...over,
});

describe('requestAdapter', () => {
  it('fails clearly without WebGPU', async () => {
    installNavigator(undefined);
    await expect(requestAdapter(true, null)).rejects.toThrow(/navigator\.gpu is missing/);
  });

  it('prefers a core adapter and asks for high performance, without a featureLevel', async () => {
    const gpu = new FakeGpu({ core: core(), compat: compatOnly() });
    installNavigator(gpu);
    const r = await requestAdapter(true, null);
    expect(r.adapter).toBe(gpu.core);
    expect(r.featureLevel).toBe('core');
    // Exactly one request; compatibility is never asked while a core adapter exists.
    expect(gpu.adapterRequests).toEqual([{ powerPreference: 'high-performance' }]);
    expect('featureLevel' in gpu.adapterRequests[0]!).toBe(false);
  });

  it('falls back to a compatibility adapter only when allowed', async () => {
    const compat = compatOnly();
    const gpu = new FakeGpu({ core: null, compat });
    installNavigator(gpu);
    const r = await requestAdapter(true, null);
    expect(r.adapter).toBe(compat);
    expect(r.featureLevel).toBe('compatibility');
    expect(gpu.adapterRequests).toEqual([
      { powerPreference: 'high-performance' },
      { powerPreference: 'high-performance', featureLevel: 'compatibility' },
    ]);
  });

  it('with no core adapter and no fallback allowed, never asks for compatibility', async () => {
    const gpu = new FakeGpu({ core: null, compat: compatOnly() });
    installNavigator(gpu);
    await expect(requestAdapter(false, null)).rejects.toThrow('No WebGPU adapter available on this machine.');
    expect(gpu.adapterRequests).toHaveLength(1);
  });

  it('names both modes when neither adapter exists', async () => {
    installNavigator(new FakeGpu({ core: null, compat: null }));
    await expect(requestAdapter(true, null)).rejects.toThrow(/core or compatibility mode/);
  });

  it('treats a compatibility-mode adapter that offers core-features-and-limits as core', async () => {
    const compat = new FakeAdapter({ features: ['core-features-and-limits'] });
    installNavigator(new FakeGpu({ core: null, compat }));
    expect((await requestAdapter(true, null)).featureLevel).toBe('core');
  });

  it('an emulated compatibility profile asks for a compatibility adapter directly', async () => {
    const gpu = new FakeGpu({ core: core(), compat: new FakeAdapter({ features: ['core-features-and-limits'] }) });
    installNavigator(gpu);
    const r = await requestAdapter(true, GPU_PROFILES.compat!);
    expect(r.adapter).toBe(gpu.compat);
    // Emulating compatibility keeps it compatibility even if the adapter could do core.
    expect(r.featureLevel).toBe('compatibility');
    expect(gpu.adapterRequests).toEqual([{ powerPreference: 'high-performance', featureLevel: 'compatibility' }]);
  });

  it('an emulated compatibility profile is refused when the page needs core, before any adapter request', async () => {
    const gpu = new FakeGpu();
    installNavigator(gpu);
    await expect(requestAdapter(false, GPU_PROFILES.compat!)).rejects.toThrow(/needs a core WebGPU adapter/);
    expect(gpu.adapterRequests).toHaveLength(0);
  });

  it('an emulated compatibility profile with no compatibility adapter fails with context', async () => {
    installNavigator(new FakeGpu({ core: core(), compat: null }));
    await expect(requestAdapter(true, GPU_PROFILES['compat-min']!)).rejects.toThrow(/core or compatibility mode/);
  });
});

describe('requestTieredDevice: required limits', () => {
  it('requests exactly the chosen tier\'s limits, plus the label', async () => {
    const gpu = new FakeGpu();
    installNavigator(gpu);
    const ctx = await requestTieredDevice(tieredReq());
    const [req] = gpu.core!.deviceRequests;
    expect(gpu.core!.deviceRequests).toHaveLength(1);
    expect(req!.label).toBe('wind_manager');
    expect(req!.requiredLimits).toEqual(ladder('high'));
    expect(ctx.tier).toBe('high');
    expect(ctx.tierNotes).toEqual([]);
  });

  it('steps down to the tier the adapter fits and requests that tier\'s limits, not the higher ones', async () => {
    const adapter = new FakeAdapter({ limits: { ...DESKTOP_LIMITS, maxBufferSize: 2_500_000_000 } });
    installNavigator(new FakeGpu({ core: adapter }));
    const ctx = await requestTieredDevice(tieredReq());
    expect(ctx.tier).toBe('medium');
    expect(adapter.deviceRequests[0]!.requiredLimits).toEqual(ladder('medium'));
    expect(ctx.tierNotes.join()).toContain('not high: maxBufferSize needs 3000000000, adapter offers 2500000000');
  });

  it('the slice\'s real needs reach the device request unchanged at every tier', async () => {
    for (const tier of ['high', 'medium', 'low'] as const) {
      const adapter = core();
      installNavigator(new FakeGpu({ core: adapter }));
      await requestTieredDevice(tieredReq({
        needs: (t) => sliceNeeds(t),
        start: () => ({ tier, heuristics: false }),
      }));
      const want = sliceNeeds(tier);
      expect(adapter.deviceRequests[0]!.requiredLimits).toEqual(want);
      // A required limit is never silently left out.
      for (const k of Object.keys(want)) expect(adapter.deviceRequests[0]!.requiredLimits).toHaveProperty(k);
    }
  });

  it('omits a limit the adapter does not report instead of passing an unknown name', async () => {
    const { maxStorageBuffersInVertexStage: _a, maxStorageBuffersInFragmentStage: _b, ...older } = DESKTOP_LIMITS;
    const adapter = new FakeAdapter({ limits: older });
    installNavigator(new FakeGpu({ core: adapter }));
    await requestTieredDevice(tieredReq({
      needs: () => ({ maxBufferSize: 1000, maxStorageBuffersInVertexStage: 4, maxStorageBuffersInFragmentStage: 6 }),
    }));
    // The fake would reject the unknown names; the request carries only the reported one.
    expect(adapter.deviceRequests[0]!.requiredLimits).toEqual({ maxBufferSize: 1000 });
  });

  it('a compatibility-mode device asks for the per-stage storage limits the slice needs', async () => {
    const adapter = compatOnly({ limits: { ...DESKTOP_LIMITS, ...COMPAT_DEFAULT_LIMITS, maxStorageBuffersInVertexStage: 8, maxStorageBuffersInFragmentStage: 8 } });
    installNavigator(new FakeGpu({ core: null, compat: adapter }));
    const ctx = await requestTieredDevice(tieredReq({
      compat: true,
      needs: (t, caps) => sliceNeeds(t, caps),
      start: () => ({ tier: 'low', heuristics: false }),
    }));
    expect(ctx.featureLevel).toBe('compatibility');
    expect(adapter.deviceRequests[0]!.requiredLimits).toMatchObject({
      maxStorageBuffersInVertexStage: 4,
      maxStorageBuffersInFragmentStage: 6,
    });
  });

  it('fails with the limit named, and never requests a device, when even the lowest tier does not fit', async () => {
    const adapter = new FakeAdapter({ limits: { ...DESKTOP_LIMITS, maxBufferSize: 500_000_000 } });
    installNavigator(new FakeGpu({ core: adapter }));
    const err = await requestTieredDevice(tieredReq()).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(GpuLimitError);
    expect(err).toMatchObject({ limit: 'maxBufferSize', required: 1_000_000_000, available: 500_000_000 });
    expect((err as Error).message).toContain('maxBufferSize');
    expect(adapter.requestDevice).not.toHaveBeenCalled();
  });

  it('adds the compatibility hint to a limit failure on a compatibility adapter', async () => {
    installNavigator(new FakeGpu({ core: null, compat: compatOnly() }));
    const err = await requestTieredDevice(tieredReq({
      compat: true,
      needs: (t, caps) => sliceNeeds(t, caps),
    })).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(GpuLimitError);
    expect((err as GpuLimitError).limit).toBe('maxStorageBuffersInVertexStage');
    expect((err as Error).message).toMatch(/compatibility-mode adapter/);
  });
});

describe('requestTieredDevice: features', () => {
  it('requests timestamp-query, shader-f16 (when asked) and core-features-and-limits when the adapter has them', async () => {
    const adapter = core();
    installNavigator(new FakeGpu({ core: adapter }));
    const ctx = await requestTieredDevice(tieredReq({ f16: true }));
    expect(adapter.deviceRequests[0]!.requiredFeatures).toEqual(['timestamp-query', 'shader-f16', 'core-features-and-limits']);
    expect(ctx.timestampQuery).toBe(true);
    expect(ctx.shaderF16).toBe(true);
    expect(ctx.featureLevel).toBe('core');
  });

  it('does not request shader-f16 unless the page asks for it, even when available', async () => {
    const adapter = core();
    installNavigator(new FakeGpu({ core: adapter }));
    const ctx = await requestTieredDevice(tieredReq({ f16: false }));
    expect(adapter.deviceRequests[0]!.requiredFeatures).not.toContain('shader-f16');
    expect(ctx.shaderF16).toBe(false);
  });

  it('requests no optional feature the adapter lacks (the fake rejects it otherwise)', async () => {
    const adapter = new FakeAdapter({ features: [] });
    installNavigator(new FakeGpu({ core: adapter }));
    const ctx = await requestTieredDevice(tieredReq({ f16: true }));
    expect(adapter.deviceRequests[0]!.requiredFeatures).toEqual([]);
    expect(ctx.timestampQuery).toBe(false);
    expect(ctx.shaderF16).toBe(false);
  });

  it('requests a page\'s optional features when the adapter has them, and starts without them when not', async () => {
    const optional = ['rg11b10ufloat-renderable'] as const;
    const has = new FakeAdapter({ features: ['rg11b10ufloat-renderable'] });
    installNavigator(new FakeGpu({ core: has }));
    await requestTieredDevice(tieredReq({ optional }));
    expect(has.deviceRequests[0]!.requiredFeatures).toEqual(['rg11b10ufloat-renderable']);

    const lacks = new FakeAdapter({ features: [] });
    installNavigator(new FakeGpu({ core: lacks }));
    await requestTieredDevice(tieredReq({ optional }));
    expect(lacks.deviceRequests[0]!.requiredFeatures).toEqual([]);
  });

  it('timestamp-query alone, f16 alone', async () => {
    const onlyTs = new FakeAdapter({ features: ['timestamp-query'] });
    installNavigator(new FakeGpu({ core: onlyTs }));
    await requestTieredDevice(tieredReq({ f16: true }));
    expect(onlyTs.deviceRequests[0]!.requiredFeatures).toEqual(['timestamp-query']);

    const onlyF16 = new FakeAdapter({ features: ['shader-f16'] });
    installNavigator(new FakeGpu({ core: onlyF16 }));
    const ctx = await requestTieredDevice(tieredReq({ f16: true }));
    expect(onlyF16.deviceRequests[0]!.requiredFeatures).toEqual(['shader-f16']);
    expect(ctx.timestampQuery).toBe(false);
  });

  it('the mobile profile filters timestamp-query and shader-f16 out of the request', async () => {
    const adapter = core();
    installNavigator(new FakeGpu({ core: adapter }));
    const ctx = await requestTieredDevice(tieredReq({
      f16: true, profile: GPU_PROFILES.mobile!, needs: (t) => sliceNeeds(t),
    }));
    expect(adapter.deviceRequests[0]!.requiredFeatures).toEqual(['core-features-and-limits']);
    expect(ctx.timestampQuery).toBe(false);
    expect(ctx.shaderF16).toBe(false);
    expect(ctx.caps.mobile).toBe(true);
  });

  it('a profile clamps requested limits to its own, never above the adapter\'s', async () => {
    const adapter = core();
    installNavigator(new FakeGpu({ core: adapter }));
    await requestTieredDevice(tieredReq({
      profile: GPU_PROFILES.baseline!,
      needs: () => ({ maxComputeInvocationsPerWorkgroup: 256, maxStorageBufferBindingSize: 134_217_728 }),
    }));
    expect(adapter.deviceRequests[0]!.requiredLimits).toEqual({
      maxComputeInvocationsPerWorkgroup: 256,
      maxStorageBufferBindingSize: 134_217_728,
    });
    // Needs above the profile's limits fail before the device request.
    const adapter2 = core();
    installNavigator(new FakeGpu({ core: adapter2 }));
    await expect(requestTieredDevice(tieredReq({
      profile: GPU_PROFILES.baseline!,
      needs: () => ({ maxComputeInvocationsPerWorkgroup: 512 }),
    }))).rejects.toThrow(/maxComputeInvocationsPerWorkgroup: needs 512, adapter supports 256/);
    expect(adapter2.requestDevice).not.toHaveBeenCalled();
  });

  it('a compatibility profile requests no core-features-and-limits even if the adapter offers it', async () => {
    const adapter = new FakeAdapter({ limits: { ...DESKTOP_LIMITS, maxStorageBuffersInVertexStage: 8 } });
    installNavigator(new FakeGpu({ core: core(), compat: adapter }));
    const ctx = await requestTieredDevice(tieredReq({
      compat: true,
      profile: GPU_PROFILES.compat!,
      needs: (t, caps) => sliceNeeds(t, caps),
      start: () => ({ tier: 'low', heuristics: false }),
    }));
    expect(adapter.deviceRequests[0]!.requiredFeatures).not.toContain('core-features-and-limits');
    expect(ctx.featureLevel).toBe('compatibility');
  });

  it('a compatibility adapter that can do core gets a core device', async () => {
    const adapter = new FakeAdapter({ features: ['core-features-and-limits'] });
    installNavigator(new FakeGpu({ core: null, compat: adapter }));
    const ctx = await requestTieredDevice(tieredReq({ compat: true }));
    expect(ctx.featureLevel).toBe('core');
    expect(adapter.deviceRequests[0]!.requiredFeatures).toEqual(['core-features-and-limits']);
  });

  it('a real compatibility adapter gets no core-features-and-limits, and reports compatibility', async () => {
    const adapter = compatOnly({ limits: { ...DESKTOP_LIMITS, maxStorageBuffersInVertexStage: 8 } });
    installNavigator(new FakeGpu({ core: null, compat: adapter }));
    const ctx = await requestTieredDevice(tieredReq({
      compat: true,
      needs: (t, caps) => sliceNeeds(t, caps),
    }));
    expect(ctx.featureLevel).toBe('compatibility');
    expect(adapter.deviceRequests[0]!.requiredFeatures).toEqual(['timestamp-query']);
  });
});

describe('requestTieredDevice: adapter policy and errors', () => {
  it('passes the chooser the adapter class (software, phone) and honours the start hook', async () => {
    const adapter = new FakeAdapter({ info: { isFallbackAdapter: true } });
    installNavigator(new FakeGpu({ core: adapter }), true);
    const start = vi.fn((_caps: AdapterCaps) => ({ tier: 'high' as Tier, heuristics: true }));
    const ctx = await requestTieredDevice(tieredReq({ start }));
    expect(start).toHaveBeenCalledOnce();
    expect(start.mock.calls[0]![0]).toMatchObject({ fallback: true, mobile: true, featureLevel: 'core' });
    // Software adapter: ceiling is low, so the low tier's limits are requested.
    expect(ctx.tier).toBe('low');
    expect(adapter.deviceRequests[0]!.requiredLimits).toEqual(ladder('low'));
    expect(ctx.tierNotes[0]).toMatch(/starting at low: software adapter/);
  });

  it('an unmodified core minimum adapter starts at medium when heuristics are on', async () => {
    const adapter = new FakeAdapter({ limits: { ...DESKTOP_LIMITS, ...CORE_DEFAULT_LIMITS } });
    installNavigator(new FakeGpu({ core: adapter }));
    const ctx = await requestTieredDevice(tieredReq({
      needs: (t) => sliceNeeds(t),
      start: () => ({ tier: 'high', heuristics: true }),
    }));
    expect(ctx.tier).toBe('medium');
    expect(adapter.deviceRequests[0]!.requiredLimits).toEqual(sliceNeeds('medium'));
  });

  it('surfaces a requestDevice failure unchanged, after a request that was itself valid', async () => {
    const boom = new Error('device lost during creation');
    const adapter = new FakeAdapter({ deviceError: boom });
    installNavigator(new FakeGpu({ core: adapter }));
    await expect(requestTieredDevice(tieredReq())).rejects.toBe(boom);
    expect(adapter.deviceRequests).toHaveLength(1);
  });

  it('surfaces the browser\'s rejection of an over-limit request with the limit named', async () => {
    // A needs() that ignores the adapter would be caught by the browser; the fake says which limit.
    const adapter = core();
    installNavigator(new FakeGpu({ core: adapter }));
    await expect(adapter.requestDevice({ requiredLimits: { maxBufferSize: 1e12 } })).rejects.toThrow(/maxBufferSize=1000000000000 exceeds/);
    await expect(adapter.requestDevice({ requiredLimits: { notALimit: 1 } })).rejects.toThrow(/unknown required limit "notALimit"/);
    await expect(adapter.requestDevice({ requiredFeatures: ['depth-clip-control' as GPUFeatureName] })).rejects.toThrow(/feature "depth-clip-control"/);
  });

  it('propagates adapter-selection errors (no WebGPU, no adapter) without requesting a device', async () => {
    installNavigator(undefined);
    await expect(requestTieredDevice(tieredReq())).rejects.toThrow(/navigator\.gpu is missing/);
    installNavigator(new FakeGpu({ core: null }));
    await expect(requestTieredDevice(tieredReq())).rejects.toThrow(/No WebGPU adapter/);
  });
});

describe('requestGpuDeviceWithLimits', () => {
  it('requests exactly the limits asked for, the label, and timestamp-query when available', async () => {
    const gpu = new FakeGpu();
    installNavigator(gpu);
    const want = { maxStorageBuffersPerShaderStage: 8, maxBufferSize: 1_000_000, maxComputeWorkgroupSizeX: 256 };
    const ctx = await requestGpuDeviceWithLimits(want);
    expect(gpu.core!.deviceRequests).toEqual([
      { label: 'wind_manager', requiredLimits: want, requiredFeatures: ['timestamp-query'] },
    ]);
    expect(ctx.timestampQuery).toBe(true);
    expect(ctx.featureLevel).toBe('core');
    // One tier, core only: no compatibility adapter is ever requested.
    expect(gpu.adapterRequests).toEqual([{ powerPreference: 'high-performance' }]);
  });

  it('requests no features when the adapter has none, and no limits for empty needs', async () => {
    const adapter = new FakeAdapter({ features: [] });
    installNavigator(new FakeGpu({ core: adapter }));
    const ctx = await requestGpuDeviceWithLimits({});
    expect(adapter.deviceRequests[0]).toEqual({ label: 'wind_manager', requiredLimits: {}, requiredFeatures: [] });
    expect(ctx.timestampQuery).toBe(false);
  });

  it('omits a needed limit the adapter does not report (older browser)', async () => {
    const { maxStorageBuffersInVertexStage: _v, ...older } = DESKTOP_LIMITS;
    const adapter = new FakeAdapter({ limits: older });
    installNavigator(new FakeGpu({ core: adapter }));
    await requestGpuDeviceWithLimits({ maxStorageBuffersInVertexStage: 4, maxBufferSize: 10 });
    expect(adapter.deviceRequests[0]!.requiredLimits).toEqual({ maxBufferSize: 10 });
  });

  it('throws GpuLimitError naming the first unmet limit and does not create a device', async () => {
    const adapter = new FakeAdapter({ limits: { ...DESKTOP_LIMITS, maxBufferSize: 100 } });
    installNavigator(new FakeGpu({ core: adapter }));
    const err = await requestGpuDeviceWithLimits({ maxComputeWorkgroupSizeX: 256, maxBufferSize: 1000 }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(GpuLimitError);
    expect(err).toMatchObject({ limit: 'maxBufferSize', required: 1000, available: 100 });
    expect((err as Error).message).toBe(
      'GPU adapter does not meet required limit maxBufferSize: needs 1000, adapter supports 100.');
    expect(adapter.requestDevice).not.toHaveBeenCalled();
  });

  it('runs the caller\'s adapter check first, on the adapter\'s limits; its error stops creation', async () => {
    const adapter = core();
    installNavigator(new FakeGpu({ core: adapter }));
    const check = vi.fn((limits: GPUSupportedLimits) => {
      if ((limits as unknown as Record<string, number>).maxBufferSize! > 0) throw new Error('app: buffer too small');
    });
    await expect(requestGpuDeviceWithLimits({ maxBufferSize: 1 }, check)).rejects.toThrow('app: buffer too small');
    expect(check).toHaveBeenCalledOnce();
    expect(check.mock.calls[0]![0]).toBe(adapter.limits);
    expect(adapter.requestDevice).not.toHaveBeenCalled();
  });

  it('surfaces a requestDevice failure unchanged', async () => {
    const boom = new Error('out of memory');
    installNavigator(new FakeGpu({ core: new FakeAdapter({ deviceError: boom }) }));
    await expect(requestGpuDeviceWithLimits({ maxBufferSize: 1 })).rejects.toBe(boom);
  });

  it('does not fall back to a compatibility adapter', async () => {
    const gpu = new FakeGpu({ core: null, compat: compatOnly() });
    installNavigator(gpu);
    await expect(requestGpuDeviceWithLimits({})).rejects.toThrow('No WebGPU adapter available on this machine.');
    expect(gpu.adapterRequests).toHaveLength(1);
  });
});
