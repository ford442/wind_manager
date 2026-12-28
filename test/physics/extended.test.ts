// The CPU twins of the extended physics (docs/physics.md "Extended physics"). Their
// values are pinned by the golden table (test/ref/goldens.test.ts); these
// tests check the properties the GPU relies on: invariances, limits,
// conservation, and that the samplers reproduce their distributions.
import { describe, expect, it } from 'vitest';
import { PHYS } from '../../src/physics/constants';
import {
  canopyDragFactor,
  canopyDragForce,
  canopyEvaporation,
  interceptionProbability,
  leafWaterCapacity,
} from '../../src/physics/canopy';
import { absorbedSunlight, groundRows, packCellData, skinInit, type CellGrid } from '../../src/physics/cellData';
import { coalescePair, coalescedRadius, type SuperDroplet } from '../../src/physics/coalescence';
import {
  clampDropSize,
  dropSizeCdf,
  erfinvApprox,
  gamma,
  lognormalMoment,
  normalCdf,
  probit,
  rosinRammlerMoment,
  sampleRadius,
  sampledMoment,
  sauterRadius,
  truncationBounds,
  type DropSizeSpec,
} from '../../src/physics/dropsize';
import { absorbedShortwave, longwaveNet, skinEquilibrium, skinStep } from '../../src/physics/surface';
import {
  confinementForce, eddyViscosityLimit, filterWidth, smagorinskyNu, strainRateMagnitude, vorticityMagnitude,
} from '../../src/physics/turbulence';
import { at } from '../helpers';

const rel = (a: number, b: number): number => Math.abs(a - b) / Math.abs(b);

describe('Smagorinsky closure', () => {
  it('|S| ignores solid-body rotation and sees pure shear', () => {
    expect(strainRateMagnitude([[0, -3], [3, 0]])).toBe(0);
    expect(strainRateMagnitude([[0, 0, 0], [0, 0, 2], [0, -2, 0]])).toBe(0);
    // du/dy = γ: |S| = |γ| in 2D and 3D.
    expect(strainRateMagnitude([[0, 0], [5, 0]])).toBeCloseTo(5, 12);
    expect(strainRateMagnitude([[0, 0, 0], [5, 0, 0], [0, 0, 0]])).toBeCloseTo(5, 12);
  });

  it('|S| is invariant under a rotation of the axes', () => {
    const g = [[0.3, -1.2], [2.0, -0.3]];
    const c = Math.cos(0.7);
    const s = Math.sin(0.7);
    const R = [[c, -s], [s, c]];
    // g' = R g Rᵀ
    const gr = R.map((_, a) => R.map((__, b) => {
      let v = 0;
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) v += at(at(R, a), i) * at(at(g, i), j) * at(at(R, b), j);
      return v;
    }));
    expect(strainRateMagnitude(gr)).toBeCloseTo(strainRateMagnitude(g), 12);
  });

  it('ν_t scales as Δ² and the limit keeps explicit diffusion stable', () => {
    const h = [0.0625, 0.0625];
    expect(filterWidth(h)).toBeCloseTo(0.0625, 15);
    expect(smagorinskyNu(0.17, 0.125, 4) / smagorinskyNu(0.17, 0.0625, 4)).toBeCloseTo(4, 12);
    const dt = 1 / 120;
    const lim = eddyViscosityLimit(dt, h);
    // dt · ν · Σ 1/h² ≤ ½ for the explicit 2·DIM+1-point diffusion
    expect(dt * lim * h.reduce((s, x) => s + 1 / (x * x), 0)).toBeCloseTo(PHYS.NU_T_CFL, 12);
    expect(PHYS.NU_T_CFL).toBeLessThan(0.5);
  });

  it('|ω| is the curl', () => {
    expect(vorticityMagnitude([[0, 1], [-1, 0]])).toBe(2);
    expect(vorticityMagnitude([[0, 0, 0], [0, 0, 0], [0, 0, 0]])).toBe(0);
  });
});

describe('vorticity confinement (non-physical)', () => {
  const dot = (a: readonly number[], b: readonly number[]) => a.reduce((acc, v, i) => acc + v * b[i]!, 0);

  it('pushes across both the vorticity and its gradient', () => {
    const g = [-1.5, 0.25, 0.8];
    const w = [0.7, -2, 1.1];
    const f = confinementForce(0.4, 0.0625, g, w);
    expect(dot(f, w)).toBeCloseTo(0, 12);
    expect(dot(f, g)).toBeCloseTo(0, 12);
  });

  it('has magnitude ε Δ |ω| when N ⟂ ω (the 2D case)', () => {
    const f = confinementForce(0.4, 0.0625, [0.5, 2, 0], [0, 0, 3]);
    expect(Math.hypot(...f)).toBeCloseTo(0.4 * 0.0625 * 3, 12);
    expect(f[2]).toBe(0);
  });

  it('depends only on the direction of ∇|ω|, and vanishes where |ω| is flat', () => {
    const a = confinementForce(0.3, 0.1, [1, 2, 0], [0, 0, 1]);
    const b = confinementForce(0.3, 0.1, [10, 20, 0], [0, 0, 1]);
    for (let i = 0; i < 3; i++) expect(b[i]).toBeCloseTo(a[i]!, 12);
    expect(confinementForce(0.3, 0.1, [1e-7, 0, 0], [0, 0, 5])).toEqual([0, 0, 0]);
    expect(confinementForce(0, 0.1, [1, 0, 0], [0, 0, 5]).map(Math.abs)).toEqual([0, 0, 0]);
  });
});

describe('canopy', () => {
  it('drag opposes the wind and the semi-implicit step never reverses it', () => {
    const f = canopyDragForce([2, -1], 0.2, 1.5);
    expect(at(f, 0)).toBeLessThan(0);
    expect(at(f, 1)).toBeGreaterThan(0);
    for (const speed of [0, 0.1, 1, 10, 1e4]) {
      const k = canopyDragFactor(speed, 0.5, 3, 1 / 60);
      expect(k).toBeGreaterThan(0);
      expect(k).toBeLessThanOrEqual(1);
    }
    // small dt: the factor is a first-order step of du/dt = F
    const dt = 1e-6;
    expect((1 - canopyDragFactor(3, 0.2, 2, dt)) * 3 / dt).toBeCloseTo(-at(canopyDragForce([3], 0.2, 2), 0), 4);
  });

  it('interception grows with leaf area and path, and is 0 without leaves', () => {
    expect(interceptionProbability(0, 5, 1)).toBe(0);
    expect(interceptionProbability(1, 1, 0.01)).toBeLessThan(interceptionProbability(2, 1, 0.01));
    expect(interceptionProbability(3, 10, 10)).toBeLessThanOrEqual(1);
  });

  it('wet leaves evaporate at most the water they hold, and not into saturated air', () => {
    const lad = 2;
    const cap = leafWaterCapacity(lad);
    expect(canopyEvaporation(lad, cap, 1, 0, 1 / 120)).toBe(0);
    expect(canopyEvaporation(lad, 0, 1, 0.02, 1 / 120)).toBe(0);
    const dq = canopyEvaporation(lad, 1e-9, 1, 0.02, 1e4);
    expect(dq * PHYS.RHO_AIR).toBeCloseTo(1e-9, 20);
    // a fuller film and more wind evaporate faster
    expect(canopyEvaporation(lad, cap, 1, 0.02, 0.01)).toBeGreaterThan(canopyEvaporation(lad, cap / 4, 1, 0.02, 0.01));
    expect(canopyEvaporation(lad, cap, 4, 0.02, 0.01)).toBeGreaterThan(canopyEvaporation(lad, cap, 1, 0.02, 0.01));
  });
});

describe('drop-size distributions', () => {
  const spec = (over: Partial<DropSizeSpec>): DropSizeSpec =>
    ({ rMinUm: 50, rMaxUm: 800, dist: 'lognormal', dScaleUm: 200, dShape: 2, ...over });

  it("Giles' erf⁻¹ is within 1e-7 of the inverse of erf", () => {
    for (const x of [-0.999, -0.9, -0.5, -0.1, 0, 0.2, 0.6, 0.95, 0.9999]) {
      const y = erfinvApprox(x);
      // erf(y) through Φ: erf(y) = 2Φ(y√2) − 1 (the CPU's erfc is good to 1.2e-7)
      expect(Math.abs(2 * normalCdf(y * Math.SQRT2) - 1 - x)).toBeLessThan(5e-7);
    }
    expect(probit(0.5)).toBe(0);
    expect(probit(0.975)).toBeCloseTo(1.959964, 5);
  });

  it('Γ matches known values', () => {
    expect(gamma(1)).toBeCloseTo(1, 14);
    expect(gamma(5)).toBeCloseTo(24, 11);
    expect(gamma(0.5)).toBeCloseTo(Math.sqrt(Math.PI), 14);
    expect(gamma(2.5)).toBeCloseTo(0.75 * Math.sqrt(Math.PI), 14);
  });

  it('the untruncated sampler reproduces the closed-form moments', () => {
    // A range wide enough that truncation removes < 1e-9 of the mass.
    const ln = spec({ rMinUm: 0.001, rMaxUm: 1e6, dScaleUm: 200, dShape: 1.6 });
    const rr = spec({ rMinUm: 0.001, rMaxUm: 1e6, dist: 'rosin-rammler', dScaleUm: 250, dShape: 2.5 });
    for (const k of [1, 2, 3]) {
      expect(rel(sampledMoment(ln, k, 20000), lognormalMoment(k, 200e-6, 1.6))).toBeLessThan(5e-3);
      expect(rel(sampledMoment(rr, k, 20000), rosinRammlerMoment(k, 250e-6, 2.5))).toBeLessThan(5e-3);
    }
  });

  it('samples stay inside [r_min, r_max] and follow the truncated CDF', () => {
    for (const dist of ['lognormal', 'rosin-rammler'] as const) {
      const s = spec({ dist, dShape: dist === 'lognormal' ? 2 : 1.6, dScaleUm: 250 });
      const b = truncationBounds(s);
      expect(b.uLo).toBeGreaterThan(0);
      expect(b.uHi).toBeLessThan(1);
      let prev = 0;
      for (let i = 0; i <= 100; i++) {
        const u = i / 100;
        const r = sampleRadius(s, u, b);
        expect(r).toBeGreaterThanOrEqual(50 * 1e-6);
        expect(r).toBeLessThanOrEqual(800 * 1e-6);
        expect(r).toBeGreaterThanOrEqual(prev); // monotone in u
        prev = r;
        if (i > 0 && i < 100) {
          const back = (dropSizeCdf(s, r) - b.uLo) / (b.uHi - b.uLo);
          expect(Math.abs(back - u)).toBeLessThan(2e-6);
        }
      }
    }
  });

  it('the log-uniform default is the original sampler', () => {
    const s = spec({ dist: 'loguniform' });
    // the micrometre fields become metres as `v * 1e-6`, as the uniform packer does
    expect(sampleRadius(s, 0.37)).toBe(50 * 1e-6 * Math.pow((800 * 1e-6) / (50 * 1e-6), 0.37));
    expect(truncationBounds(s)).toEqual({ uLo: 0, uHi: 1 });
  });

  it('a broader spectrum has a larger Sauter radius at the same median', () => {
    const narrow = sauterRadius(spec({ dShape: 1.2 }));
    const broad = sauterRadius(spec({ dShape: 2.5 }));
    expect(broad).toBeGreaterThan(narrow);
  });

  it('clamping repairs bad specs', () => {
    const s = { rMinUm: 50, rMaxUm: 800, dist: 'nope', dScaleUm: Number.NaN, dShape: 0.2 } as unknown as DropSizeSpec;
    clampDropSize(s);
    expect(s.dist).toBe('loguniform');
    expect(Number.isFinite(s.dScaleUm)).toBe(true);
    expect(s.dShape).toBeGreaterThanOrEqual(1.05);
  });
});

describe('collision–coalescence', () => {
  const mass = (d: SuperDroplet): number => d.mult * d.radius ** 3;
  const mom = (d: SuperDroplet, i: number): number => d.mult * d.radius ** 3 * at(d.vel, i);

  it('conserves water and momentum, and the drop count by γ ξ_k', () => {
    const a: SuperDroplet = { mult: 100, radius: 50e-6, vel: [0.1, -0.3] };
    const b: SuperDroplet = { mult: 7, radius: 300e-6, vel: [0.0, -2.0] };
    const [a2, b2] = coalescePair(a, b, 3);
    expect(rel(mass(a2) + mass(b2), mass(a) + mass(b))).toBeLessThan(1e-12);
    for (const i of [0, 1]) expect(mom(a2, i) + mom(b2, i)).toBeCloseTo(mom(a, i) + mom(b, i), 18);
    expect(a2.mult + b2.mult).toBe(a.mult + b.mult - 3 * b.mult);
    expect(b2.radius).toBeCloseTo(coalescedRadius(50e-6, 300e-6, 3), 15);
  });

  it('two single drops merge into one (the slice)', () => {
    const [a2, b2] = coalescePair({ mult: 1, radius: 100e-6, vel: [0, -1] }, { mult: 1, radius: 200e-6, vel: [0, -2] }, 1);
    const alive = [a2, b2].filter((d) => d.mult >= 0.5);
    expect(alive).toHaveLength(1);
    expect(at(alive, 0).radius).toBeCloseTo(Math.cbrt(100e-6 ** 3 + 200e-6 ** 3), 15);
  });

  it('γ = 0 changes nothing', () => {
    const a: SuperDroplet = { mult: 3, radius: 1e-4, vel: [0, 0] };
    const b: SuperDroplet = { mult: 2, radius: 2e-4, vel: [1, 0] };
    expect(coalescePair(a, b, 0)).toEqual([a, b]);
  });
});

describe('surface energy balance', () => {
  it('equilibrium balances the budget, and shade is cooler than sun', () => {
    const sw = absorbedShortwave(850, 0.8, 1, 0.8);
    const t = skinEquilibrium(sw, 30);
    const resid = sw - longwaveNet(t, 30) - (PHYS.SEB_H_FREE + PHYS.SEB_SOIL_G) * (t - 30);
    expect(Math.abs(resid)).toBeLessThan(1e-9);
    expect(t).toBeGreaterThan(45);
    expect(skinEquilibrium(absorbedShortwave(850, 0.8, 0, 0.8), 30)).toBeLessThan(t);
  });

  it('an equilibrium skin stays put, and the step is stable at any dt', () => {
    const sw = 600;
    const teq = skinEquilibrium(sw, 30);
    expect(skinStep(teq, sw, 30, 0.005, 0, 0, 30, 1 / 120).ts).toBeCloseTo(teq, 10);
    for (const dt of [1 / 120, 1, 60, 3600]) {
      const r = skinStep(80, sw, 30, 0.005, 0, 0, 30, dt);
      expect(r.ts).toBeLessThan(80);
      expect(r.ts).toBeGreaterThan(teq - 1);
    }
  });

  it('wet ground evaporates and runs cooler; dry ground does not evaporate', () => {
    const dry = skinStep(45, 600, 30, 0.005, 0, 1, 30, 10);
    const wet = skinStep(45, 600, 30, 0.005, 1, 1, 30, 10);
    expect(dry.e).toBe(0);
    expect(wet.e).toBeGreaterThan(0);
    expect(wet.ts).toBeLessThan(dry.ts);
  });
});

describe('cell data: ground rows and insolation', () => {
  // 8 × 6 grid of 1 m cells: a 1-cell solid at (4, 0) and a leafy cell at (2, 3).
  const g: CellGrid = { n: [8, 6], h: [1, 1] };
  const mask = new Uint32Array(48);
  mask[4] = 1;
  const lad = new Float32Array(48);
  lad[3 * 8 + 2] = 2;
  const rows = groundRows(g, mask, null);
  const overhead = { dir: [0, 1], flux: 800 };

  it('flat ground starts at row 0, terrain cells raise it', () => {
    expect([...rows]).toEqual(new Array(8).fill(0));
    const t = new Uint32Array(48);
    t[1] = 9;
    t[8 + 1] = 9;
    expect(at(groundRows(g, t, 9), 1)).toBe(2);
  });

  it('the overhead sun: full beam on open ground, -1 under a solid, leaf shade under a crown', () => {
    const sw = absorbedSunlight(g, mask, lad, rows, overhead);
    const open = absorbedShortwave(800, 1, 1, 1);
    expect(at(sw, 0)).toBeCloseTo(open, 3);
    expect(at(sw, 4)).toBe(-1);
    const tau = Math.exp(-PHYS.LEAF_G * 2 * 1);
    expect(at(sw, 2)).toBeCloseTo(absorbedShortwave(800, 1, tau, 1), 0);
    expect(at(sw, 2)).toBeLessThan(open);
  });

  it('a low sun casts a solid shadow beside the solid', () => {
    const tall = new Uint32Array(48);
    for (let j = 0; j < 4; j++) tall[j * 8 + 4] = 1;
    const s = Math.SQRT1_2;
    // sun toward +x, 45° up: column 3 looks through the wall at column 4
    const sw = absorbedSunlight(g, tall, new Float32Array(48), rows, { dir: [s, s], flux: 800 });
    expect(at(sw, 3)).toBeCloseTo(absorbedShortwave(800, s, 0, s), 3);
    expect(at(sw, 6)).toBeCloseTo(absorbedShortwave(800, s, 1, s), 3);
  });

  it('packs LAD, sunlight and ground rows after the mask, and starts the skin in equilibrium', () => {
    const sw = absorbedSunlight(g, mask, lad, rows, overhead);
    const words = packCellData(g, { lad, sw, groundRow: rows });
    expect(words.length).toBe(48 + 2 * 8);
    expect(new Float32Array(words.buffer, 0, 48)[3 * 8 + 2]).toBe(2);
    expect(new Float32Array(words.buffer, 48 * 4, 8)[4]).toBe(-1);
    const skin = skinInit(sw, 30);
    expect(at(skin, 4)).toBe(30);
    expect(at(skin, 0)).toBeCloseTo(skinEquilibrium(at(sw, 0), 30), 4);
  });
});
