import { describe, expect, it } from 'vitest';
import {
  BENCHMARK_BUDGET_MS, COMPAT_DEFAULT_LIMITS, CORE_DEFAULT_LIMITS, GPU_PROFILES, GpuLimitError, TIERS,
  applyProfile, benchmarkVerdict, chooseTier, lowerTier, median, minTier, requestableLimits, tierCeiling, unmetLimit,
  type AdapterCaps, type Tier, type TierNeeds,
} from '../../src/gpu/tiers';
import { SLICE_TIERS, sliceNeeds } from '../../src/sim/tiers';
import { VOLUME_TIERS, volumeNeeds } from '../../src/volume/tiers';

/** A desktop discrete GPU as Chrome reports it (bucketed). */
const desktop: AdapterCaps = {
  featureLevel: 'core',
  limits: {
    ...CORE_DEFAULT_LIMITS,
    maxStorageBuffersPerShaderStage: 10,
    maxStorageBufferBindingSize: 2 ** 31,
    maxBufferSize: 2 ** 32,
    maxComputeInvocationsPerWorkgroup: 1024,
    maxComputeWorkgroupSizeX: 1024,
  },
  features: new Set(['timestamp-query', 'shader-f16']),
  fallback: false,
  mobile: false,
  label: 'test desktop',
};

const caps = (over: Partial<AdapterCaps>): AdapterCaps => ({ ...desktop, ...over });

describe('tier order', () => {
  it('steps down high → medium → low → null', () => {
    expect(TIERS).toEqual(['high', 'medium', 'low']);
    expect(lowerTier('high')).toBe('medium');
    expect(lowerTier('medium')).toBe('low');
    expect(lowerTier('low')).toBeNull();
    expect(minTier('high', 'low')).toBe('low');
    expect(minTier('medium', 'high')).toBe('medium');
  });
});

describe('unmetLimit / requestableLimits', () => {
  it('names the first limit below the need', () => {
    const c = caps({ limits: { ...desktop.limits, maxStorageBuffersPerShaderStage: 4 } });
    expect(unmetLimit({ maxStorageBuffersPerShaderStage: 8 }, c)).toEqual({
      limit: 'maxStorageBuffersPerShaderStage', required: 8, available: 4,
    });
    expect(unmetLimit({ maxStorageBuffersPerShaderStage: 4 }, c)).toBeNull();
  });

  it('treats a limit the browser does not report as met, and does not request it', () => {
    const { maxStorageBuffersInVertexStage: _, ...older } = desktop.limits;
    const c = caps({ limits: older });
    const want: TierNeeds = { maxStorageBuffersInVertexStage: 4, maxBufferSize: 1024 };
    expect(unmetLimit(want, c)).toBeNull();
    expect(requestableLimits(want, c)).toEqual({ maxBufferSize: 1024 });
  });
});

describe('chooseTier', () => {
  const ladder = (t: Tier): TierNeeds => ({ maxBufferSize: { high: 300, medium: 200, low: 100 }[t] });

  it('takes the best tier that fits', () => {
    expect(chooseTier(ladder, caps({ limits: { maxBufferSize: 1000 } })).tier).toBe('high');
    const c = chooseTier(ladder, caps({ limits: { maxBufferSize: 250 } }));
    expect(c.tier).toBe('medium');
    expect(c.limits).toEqual({ maxBufferSize: 200 });
    expect(c.notes.join()).toContain('maxBufferSize needs 300');
  });

  it('throws GpuLimitError naming the limit when even low does not fit', () => {
    expect(() => chooseTier(ladder, caps({ limits: { maxBufferSize: 50 } }))).toThrow(GpuLimitError);
    try {
      chooseTier(ladder, caps({ limits: { maxBufferSize: 50 } }));
    } catch (e) {
      expect(e).toMatchObject({ limit: 'maxBufferSize', required: 100, available: 50 });
    }
  });

  it('starts at the ceiling of the adapter class, unless heuristics are off', () => {
    const phone = caps({ mobile: true });
    expect(chooseTier(ladder, phone).tier).toBe('medium');
    expect(chooseTier(ladder, phone, { heuristics: false }).tier).toBe('high');
    expect(chooseTier(ladder, phone, { start: 'low' }).tier).toBe('low');
  });
});

describe('tierCeiling', () => {
  it('software and compatibility adapters start low; phones and minimum-limit adapters medium', () => {
    expect(tierCeiling(desktop)).toBeNull();
    expect(tierCeiling(caps({ fallback: true }))?.tier).toBe('low');
    expect(tierCeiling(caps({ featureLevel: 'compatibility' }))?.tier).toBe('low');
    expect(tierCeiling(caps({ mobile: true }))?.tier).toBe('medium');
    expect(tierCeiling(caps({ limits: CORE_DEFAULT_LIMITS }))?.tier).toBe('medium');
  });
});

describe('GPU profiles', () => {
  it('clamp limits, drop features and replace the device class', () => {
    const phone = applyProfile(caps({ fallback: true }), GPU_PROFILES.mobile!);
    expect(phone.limits.maxComputeInvocationsPerWorkgroup).toBe(256);
    expect(phone.limits.maxStorageBufferBindingSize).toBe(CORE_DEFAULT_LIMITS.maxStorageBufferBindingSize);
    expect(phone.features.has('timestamp-query')).toBe(false);
    expect(phone.features.has('shader-f16')).toBe(false);
    expect(phone.mobile).toBe(true);
    expect(phone.fallback).toBe(false);
    // Never raises a limit above the adapter's own.
    const small = applyProfile(caps({ limits: { maxBufferSize: 1000 } }), GPU_PROFILES.baseline!);
    expect(small.limits.maxBufferSize).toBe(1000);
    expect(applyProfile(desktop, null)).toBe(desktop);
  });
});

describe('app tiers', () => {
  it('slice and volume fit WebGPU core minimum limits at every tier', () => {
    const baseline = applyProfile(desktop, GPU_PROFILES.baseline!);
    for (const t of TIERS) {
      expect(unmetLimit(sliceNeeds(t), baseline)).toBeNull();
      expect(unmetLimit(volumeNeeds(t), baseline)).toBeNull();
    }
  });

  it('a phone gets a reduced tier, not an error', () => {
    const phone = applyProfile(desktop, GPU_PROFILES.mobile!);
    expect(chooseTier((t) => sliceNeeds(t, phone), phone).tier).toBe('medium');
    expect(chooseTier(volumeNeeds, phone).tier).toBe('medium');
  });

  it('the slice on compatibility mode needs vertex and fragment storage buffers', () => {
    const compat = applyProfile(desktop, GPU_PROFILES.compat!);
    expect(chooseTier((t) => sliceNeeds(t, compat), compat).tier).toBe('low');
    const min = applyProfile(desktop, GPU_PROFILES['compat-min']!);
    expect(min.limits.maxStorageBuffersInVertexStage).toBe(COMPAT_DEFAULT_LIMITS.maxStorageBuffersInVertexStage);
    expect(() => chooseTier((t) => sliceNeeds(t, min), min)).toThrow(/maxStorageBuffersInVertexStage/);
  });

  it('a lower tier never needs more than a higher one', () => {
    for (const needs of [(t: Tier) => sliceNeeds(t, { featureLevel: 'compatibility' }), volumeNeeds]) {
      for (const [hi, lo] of [['high', 'medium'], ['medium', 'low']] as const) {
        const a = needs(hi);
        const b = needs(lo);
        for (const [k, v] of Object.entries(b)) expect(v).toBeLessThanOrEqual(a[k as keyof TierNeeds] ?? Infinity);
      }
    }
  });

  it('high is the app as it was', () => {
    expect(SLICE_TIERS.high).toMatchObject({ nx: 512, ny: 128, maxDroplets: 200_000 });
    expect(VOLUME_TIERS.high).toMatchObject({ grid: 'yard', maxDroplets: 200_000, parcelScale: 1, quality: 'medium' });
  });
});

describe('benchmark', () => {
  it('steps down only when over budget, and not below low', () => {
    const at = (ms: number, source: 'timestamp' | 'wall' = 'timestamp') => ({ msPerFrame: ms, source, frames: 8 });
    expect(benchmarkVerdict('high', at(BENCHMARK_BUDGET_MS.timestamp))).toBeNull();
    expect(benchmarkVerdict('high', at(BENCHMARK_BUDGET_MS.timestamp + 1))).toBe('medium');
    expect(benchmarkVerdict('medium', at(25, 'wall'))).toBeNull();
    expect(benchmarkVerdict('medium', at(99, 'wall'))).toBe('low');
    expect(benchmarkVerdict('low', at(999))).toBeNull();
  });

  it('median ignores one slow frame', () => {
    expect(median([5, 6, 500, 7, 6])).toBe(6);
    expect(median([4, 8])).toBe(6);
    expect(median([])).toBeNaN();
  });
});
