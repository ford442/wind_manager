import { describe, expect, it } from 'vitest';
import { ADVANCED_DEFAULTS, GRID_MAX_NX, GRID_MAX_NY, resetAdvancedToDefaults, sanitizeAdvancedParams } from '../../src/sim/advanced';
import { EMITTER_MARGIN } from '../../src/sim/emitters';
import { defaultParams } from '../../src/sim/params';

describe('sanitizeAdvancedParams', () => {
  it('is idempotent: a sanitized state is a fixed point', () => {
    const p = defaultParams();
    sanitizeAdvancedParams(p);
    const settled = JSON.stringify(p);
    const again = sanitizeAdvancedParams(p);
    expect(JSON.stringify(p)).toBe(settled);
    expect(again.adjusted).toEqual([]);
    expect(again.needsGridRebuild).toBe(false);
  });

  it('snaps the grid to multiples of eight within [64, max]', () => {
    const p = defaultParams();
    p.nx = 1000;
    p.ny = 10;
    const result = sanitizeAdvancedParams(p, { nx: 512, ny: 128 });
    expect(p.nx).toBe(GRID_MAX_NX);
    expect(p.ny).toBe(64);
    expect(GRID_MAX_NY).toBeGreaterThanOrEqual(p.ny);
    expect(result.needsGridRebuild).toBe(true);
  });

  it('caps the timestep and damping, floors relaxation', () => {
    const p = defaultParams();
    p.dt = 1;
    p.damp = 5;
    p.relax = 0;
    const result = sanitizeAdvancedParams(p);
    expect(p.dt).toBe(1 / 40);
    expect(p.damp).toBe(0.12);
    expect(p.relax).toBe(0.002);
    expect(result.adjusted).toEqual(expect.arrayContaining(['Timestep capped at 25 ms', 'Damping capped at 0.120']));
    p.dt = 1e-6;
    sanitizeAdvancedParams(p);
    expect(p.dt).toBe(1 / 480);
  });

  it('rounds substeps and pressure cycles into range, and survives NaN cycles', () => {
    const p = defaultParams();
    p.substeps = 99;
    p.pressureCycles = Number.NaN;
    sanitizeAdvancedParams(p);
    expect(p.substeps).toBe(8);
    expect(p.pressureCycles).toBe(ADVANCED_DEFAULTS.pressureCycles);
    // A short timestep keeps the advection-limit rule from adding substeps back.
    p.dt = 1 / 480;
    p.substeps = 0.2;
    p.pressureCycles = 17;
    sanitizeAdvancedParams(p);
    expect(p.substeps).toBe(1);
    expect(p.pressureCycles).toBe(4);
  });

  it('clamps the domain and pulls emitters inside it', () => {
    const p = defaultParams();
    p.domainW = 1000;
    p.domainH = 0;
    const em = p.emitters[0]!;
    em.x = 5000;
    em.y = -3;
    sanitizeAdvancedParams(p);
    expect(p.domainW).toBe(40);
    expect(p.domainH).toBe(4);
    expect(em.x).toBe(40 - EMITTER_MARGIN);
    expect(em.y).toBe(EMITTER_MARGIN);
  });

  it('resetAdvancedToDefaults restores every advanced key', () => {
    const p = defaultParams();
    Object.assign(p, { dt: 0.01, substeps: 5, damp: 0.1, nx: 64 });
    resetAdvancedToDefaults(p);
    for (const [key, value] of Object.entries(ADVANCED_DEFAULTS)) expect(p).toHaveProperty(key, value);
  });
});
