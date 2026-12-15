import { describe, expect, it } from 'vitest';
import { defaultParams } from '../../src/sim/params';
import { SLICE_TIERS, applySliceTier, sliceLargestBuffer } from '../../src/sim/tiers';
import { resetAdvancedToDefaults, sanitizeAdvancedParams } from '../../src/sim/advanced';
import { applyPreset, getPreset } from '../../src/sim/presets';
import { applySavedState, serializeState } from '../../src/sim/state';
import { defaultVolumeParams, waterFlowGs } from '../../src/volume/params';
import { VOLUME_TIERS, applyVolumeTier, tierGrids } from '../../src/volume/tiers';

describe('slice tiers', () => {
  it('a default grid follows the tier; a chosen one is kept within its caps', () => {
    const p = defaultParams();
    applySliceTier(p, 'low');
    expect([p.nx, p.ny, p.maxDroplets, p.tier]).toEqual([256, 64, 100_000, 'low']);
    applySliceTier(p, 'medium');
    expect([p.nx, p.ny]).toEqual([384, 96]);

    const q = defaultParams();
    q.nx = 320;
    q.ny = 200;
    applySliceTier(q, 'low');
    expect([q.nx, q.ny]).toEqual([256, 128]);
  });

  it('the advanced panel stops at the tier caps, and its reset gives the tier default', () => {
    const p = defaultParams();
    applySliceTier(p, 'low');
    p.nx = 512;
    p.ny = 256;
    const r = sanitizeAdvancedParams(p);
    expect([p.nx, p.ny]).toEqual([SLICE_TIERS.low.maxNx, SLICE_TIERS.low.maxNy]);
    expect(r.adjusted.join()).toContain("low tier's largest");
    resetAdvancedToDefaults(p);
    expect([p.nx, p.ny]).toEqual([256, 64]);
  });

  it('presets and the default grid of a link keep the device tier', () => {
    const p = defaultParams();
    applySliceTier(p, 'low');
    applyPreset(p, getPreset('house-spray')!);
    expect([p.tier, p.maxDroplets, p.nx, p.ny]).toEqual(['low', 100_000, 256, 64]);

    const link = serializeState(defaultParams());
    applySavedState(p, link);
    expect([p.nx, p.ny, p.tier]).toEqual([256, 64, 'low']);
  });

  it('the largest buffer shrinks with the tier', () => {
    expect(sliceLargestBuffer('low')).toBeLessThan(sliceLargestBuffer('high'));
  });
});

describe('volume tiers', () => {
  it('low: coarse grid, smaller pool, same water flow per hose', () => {
    const p = defaultVolumeParams();
    const em = p.emitters[0]!;
    const flowHigh = waterFlowGs(em);
    applyVolumeTier(p, 'low');
    expect([p.gridId, p.maxDroplets, p.parcelScale, p.quality]).toEqual(['coarse', 50_000, 0.25, 'low']);
    // Parcels per second × drops per parcel is what the GPU emits (src/volume/step.ts).
    const parcels = em.rate * p.parcelScale;
    const dropsEach = em.dropsPerParcel / p.parcelScale;
    expect(parcels * dropsEach).toBeCloseTo(em.rate * em.dropsPerParcel, 6);
    expect(waterFlowGs(em)).toBe(flowHigh);
  });

  it('keeps a chosen grid and quality the tier offers', () => {
    const p = defaultVolumeParams();
    p.gridId = 'slab';
    p.quality = 'high';
    applyVolumeTier(p, 'medium');
    expect([p.gridId, p.quality]).toEqual(['slab', 'high']);
    applyVolumeTier(p, 'low');
    expect(p.gridId).toBe(VOLUME_TIERS.low.grid);
    expect(tierGrids('low').map((g) => g.id)).toEqual(['yard', 'coarse']);
  });
});
