// CPU checks of the yard-volume pressure topology (src/volume/pressure.ts)
// that pressure.wgsl consumes (face projection): the operator is the compact face
// Laplacian -D_f G_f with the shader's boundary rules, the coarse levels are
// Galerkin, and the V-cycle the shader runs converges. No solve runs on the
// CPU in the app.
import { describe, expect, it } from 'vitest';
import { VOLUME_GRIDS, levelDims } from '../../src/volume/grid';
import {
  VOL_PRESSURE_COARSE_SMOOTHS,
  VOL_PRESSURE_CYCLES,
  VOL_PRESSURE_LEVELS,
  VOL_PRESSURE_OMEGA,
  VOL_PRESSURE_OVERCORRECT,
  VOL_PRESSURE_SMOOTHS,
  volPressureHierarchy,
  type VolPressureGrid,
} from '../../src/volume/pressure';
import { solverPrelude, VOLUME_VARIANT } from '../../src/solver/variant';
import { at, l2, maxAbs } from '../helpers';

// Node layout: 3 edge weights, diagonal, fluid flag, padding (VOL_PRESSURE_NODE_BYTES = 32).
const W = 8, DIAG = 6, FLUID = 7;

type Spacing = [number, number, number];

describe('constants shared with pressure.wgsl', () => {
  // The shader reads them from the volume variant's generated prelude.
  const prelude = solverPrelude(VOLUME_VARIANT);
  const wgslConst = (name: string) => Number(new RegExp(`const ${name} : f32 = ([0-9.]+);`).exec(prelude)?.[1]);

  it('MG_OMEGA matches VOL_PRESSURE_OMEGA', () => {
    expect(Math.fround(wgslConst('MG_OMEGA'))).toBe(Math.fround(VOL_PRESSURE_OMEGA));
  });
  it('MG_OVERCORRECT matches VOL_PRESSURE_OVERCORRECT', () => {
    expect(wgslConst('MG_OVERCORRECT')).toBe(VOL_PRESSURE_OVERCORRECT);
  });
  it('the variant runs the V-cycle checked here', () => {
    expect(VOLUME_VARIANT.multigrid).toMatchObject({
      stride: 1, smooths: VOL_PRESSURE_SMOOTHS, coarseSmooths: VOL_PRESSURE_COARSE_SMOOTHS,
    });
  });
  it('smoothing counts finish in p0 (even)', () => {
    expect(VOL_PRESSURE_SMOOTHS % 2).toBe(0);
    expect(VOL_PRESSURE_COARSE_SMOOTHS % 2).toBe(0);
  });
});

const cells = (level: VolPressureGrid) => level.nx * level.ny * level.nz;

/** A p, as pressure_smooth applies it (positive-direction edges on the lower node). */
function matrix(level: VolPressureGrid, p: Float64Array): Float64Array {
  const a = new Float32Array(level.nodes);
  const n = cells(level);
  const offsets = [1, level.nx, level.nx * level.ny];
  const out = Float64Array.from(p, (v, k) => at(a, k * W + DIAG) * v);
  for (let k = 0; k < n; k++) {
    for (let d = 0; d < 3; d++) {
      const w = at(a, k * W + d);
      if (!w) continue;
      const j = k + at(offsets, d);
      out[k] = at(out, k) - w * at(p, j);
      out[j] = at(out, j) - w * at(p, k);
    }
  }
  return out;
}

/** How a level stores its scalars: f32 (exact enough here) or rounded to f16. */
type Store = (x: number) => number;
const exact: Store = (x) => x;

/** Round to the nearest f16 (ties to even), as a store into array<f16> does. */
const f16round: Store = (x) => {
  if (!Number.isFinite(x) || x === 0) return x;
  const a = Math.abs(x);
  if (a >= 65520) return Math.sign(x) * Infinity;
  let e = Math.max(Math.floor(Math.log2(a)), -14);
  if (2 ** e > a && e > -14) e--;
  const ulp = 2 ** (e - 10);
  const q = a / ulp, f = Math.floor(q);
  const n = q - f > 0.5 || (q - f === 0.5 && f % 2 === 1) ? f + 1 : f;
  return Math.sign(x) * n * ulp;
};

function smooth(level: VolPressureGrid, b: Float64Array, p: Float64Array, count: number, store = exact): Float64Array {
  const a = new Float32Array(level.nodes);
  const flags = new Uint32Array(level.nodes);
  for (let it = 0; it < count; it++) {
    const ap = matrix(level, p);
    p = Float64Array.from(p, (v, k) =>
      at(flags, k * W + FLUID) && at(a, k * W + DIAG) > 0
        ? store(v + VOL_PRESSURE_OMEGA * (at(b, k) - at(ap, k)) / at(a, k * W + DIAG))
        : 0);
  }
  return p;
}

const parentOf = (fine: VolPressureGrid, coarse: VolPressureGrid) => (k: number) => {
  const x = k % fine.nx, y = Math.floor(k / fine.nx) % fine.ny, z = Math.floor(k / (fine.nx * fine.ny));
  return ((z >> 1) * coarse.ny + (y >> 1)) * coarse.nx + (x >> 1);
};

/**
 * The V-cycle pressure.wgsl runs (vCycle in src/solver/solver.ts). `below`
 * is how the levels below the finest store p and the right-hand side: f16
 * with shader-f16 (F16_FINE_PRESSURE / F16_COARSE_PRESSURE), arithmetic in f32.
 */
function cycle(levels: VolPressureGrid[], b: Float64Array, p: Float64Array, index = 0, below = exact): Float64Array {
  const level = at(levels, index);
  const own = index === 0 ? exact : below;
  if (index === levels.length - 1) return smooth(level, b, p, VOL_PRESSURE_COARSE_SMOOTHS, own);
  p = smooth(level, b, p, VOL_PRESSURE_SMOOTHS, own);
  const ap = matrix(level, p);
  const coarse = at(levels, index + 1);
  const parent = parentOf(level, coarse);
  const flags = new Uint32Array(level.nodes);
  const r = new Float64Array(cells(coarse));
  for (let k = 0; k < b.length; k++) {
    if (at(flags, k * W + FLUID)) r[parent(k)] = at(r, parent(k)) + at(b, k) - at(ap, k);
  }
  const corr = cycle(levels, r.map(below), new Float64Array(r.length), index + 1, below);
  for (let k = 0; k < p.length; k++) {
    if (at(flags, k * W + FLUID)) p[k] = own(at(p, k) + VOL_PRESSURE_OVERCORRECT * at(corr, parent(k)));
  }
  return smooth(level, b, p, VOL_PRESSURE_SMOOTHS, own);
}

/** h.x² |G_f p|² over every face project_face uses (interior fluid faces + the open top). */
function faceEnergy(p: Float64Array, solid: Uint32Array, [nx, ny, nz]: Spacing, h: Spacing): number {
  const idx = (x: number, y: number, z: number) => (z * ny + y) * nx + x;
  const fluid = (x: number, y: number, z: number) =>
    x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz && !solid[idx(x, y, z)];
  const [hx, hy, hz] = h;
  let e = 0;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    if (!fluid(x, y, z)) continue;
    const k = idx(x, y, z);
    if (fluid(x + 1, y, z)) e += ((at(p, idx(x + 1, y, z)) - at(p, k)) / hx) ** 2;
    if (fluid(x, y + 1, z)) e += ((at(p, idx(x, y + 1, z)) - at(p, k)) / hy) ** 2;
    if (fluid(x, y, z + 1)) e += ((at(p, idx(x, y, z + 1)) - at(p, k)) / hz) ** 2;
    if (y === ny - 1) e += (at(p, k) / hy) ** 2;
  }
  return hx ** 2 * e;
}

/** A flat solve: 30 Jacobi sweeps of the same operator. */
function flatJacobi(level: VolPressureGrid, b: Float64Array): Float64Array {
  const a = new Float32Array(level.nodes);
  const flags = new Uint32Array(level.nodes);
  let p = new Float64Array(b.length);
  for (let it = 0; it < 30; it++) {
    const ap = matrix(level, p);
    p = Float64Array.from(p, (v, k) =>
      at(flags, k * W + FLUID) ? v + (at(b, k) - at(ap, k)) / at(a, k * W + DIAG) : 0);
  }
  return p;
}

interface Case {
  name: string;
  n: Spacing;
  h: Spacing;
  obstacles: boolean;
  /** Anisotropic cells converge more slowly with a point smoother. */
  slow?: boolean;
}

const cases: Case[] = [
  { name: 'cubic, all fluid', n: [32, 16, 24], h: [1, 1, 1], obstacles: false },
  { name: 'cubic, house + trunk', n: [32, 16, 24], h: [1, 1, 1], obstacles: true },
  // Strongly anisotropic cells (the literal 256 × 48 × 8 budget): isotropic
  // coarsening with a point smoother converges more slowly here, which is
  // why the default grid uses cubic cells.
  { name: 'slab cells (hz = 4 hx), house + trunk', n: [32, 16, 8], h: [1, 1.5, 4], obstacles: true, slow: true },
  { name: 'default yard grid, house + trunk', n: [96, 24, 48], h: [1, 1, 1], obstacles: true },
];

describe.each(cases)('volume pressure: $name', (c) => {
  const [nx, ny, nz] = c.n;
  const n = nx * ny * nz;
  const idx = (x: number, y: number, z: number) => (z * ny + y) * nx + x;
  const solid = new Uint32Array(n);
  if (c.obstacles) {
    for (let z = 3; z < Math.min(nz - 3, 12); z++) for (let y = 0; y < 6; y++) for (let x = 6; x < 13; x++) solid[idx(x, y, z)] = 1;
    for (let y = 0; y < 8; y++) solid[idx(21, y, Math.floor(nz / 2))] = 2;
  }
  const levels = volPressureHierarchy(nx, ny, nz, c.h, solid);
  const fine = at(levels, 0);
  const flags = new Uint32Array(fine.nodes);
  const fluidField = (f: (k: number) => number) =>
    Float64Array.from({ length: n }, (_, k) => (at(flags, k * W + FLUID) ? f(k) : 0));

  it('has at least three levels', () => {
    expect(levels.length).toBeGreaterThanOrEqual(3);
  });

  it('A equals -D_f G_f with the shader walls (pᵀ A p = h.x² |G_f p|²)', () => {
    const p = fluidField((k) => Math.sin(k * 1.7) + Math.cos(k * 0.3));
    const ap = matrix(fine, p);
    const energy = p.reduce((s, v, k) => s + v * at(ap, k), 0);
    const grad = faceEnergy(p, solid, c.n, c.h);
    expect(Math.abs(energy - grad)).toBeLessThan(1e-4 * Math.max(1, grad));
  });

  it('coarse levels are Galerkin (Pᵀ A P)', () => {
    for (let i = 0; i < levels.length - 1; i++) {
      const f = at(levels, i), coarse = at(levels, i + 1);
      const active = new Uint32Array(coarse.nodes);
      const parent = parentOf(f, coarse);
      const cp = Float64Array.from({ length: cells(coarse) }, (_, k) =>
        at(active, k * W + FLUID) ? Math.sin(k * 0.7) : 0);
      const afp = matrix(f, Float64Array.from({ length: cells(f) }, (_, k) => at(cp, parent(k))));
      const rap = new Float64Array(cp.length);
      for (let k = 0; k < afp.length; k++) {
        if (at(active, parent(k) * W + FLUID)) rap[parent(k)] = at(rap, parent(k)) + at(afp, k);
      }
      expect(maxAbs(matrix(coarse, cp).map((v, k) => v - at(rap, k)))).toBeLessThan(1e-4);
    }
  });

  it('V-cycles converge and beat 30 Jacobi sweeps', () => {
    // A gust-like right-hand side: yard-scale smooth part plus cell-scale noise.
    const rhs = fluidField((k) => {
      const x = k % nx, y = Math.floor(k / nx) % ny, z = Math.floor(k / (nx * ny));
      return Math.cos(x * Math.PI / nx) * Math.cos(z * Math.PI / nz) * Math.cos(y * Math.PI / (2 * ny)) +
        0.3 * Math.sin(k * 1.3);
    });
    const residual = (q: Float64Array) => l2(matrix(fine, q).map((v, k) => at(rhs, k) - v)) / l2(rhs);
    // Three substeps' worth of warm-started V-cycles on a fixed right-hand side.
    let mg: Float64Array = new Float64Array(n);
    const history: number[] = [];
    for (let k = 0; k < 3 * VOL_PRESSURE_CYCLES; k++) {
      mg = cycle(levels, rhs, mg);
      history.push(residual(mg));
    }
    const oneSubstep = at(history, VOL_PRESSURE_CYCLES - 1);
    const threeSubsteps = at(history, history.length - 1);
    expect(oneSubstep).toBeLessThan(residual(flatJacobi(fine, rhs)));
    const [oneStep, threeSteps] = c.slow ? [0.7, 0.2] : [0.35, 0.05];
    expect(oneSubstep).toBeLessThan(oneStep);
    expect(threeSubsteps).toBeLessThan(threeSteps);
    for (let k = 0; k < n; k++) if (solid[k]) expect(at(mg, k)).toBe(0);

    // The shader-f16 path: the same cycles with f16 coarse levels converge as
    // far (the fine level, in f32, removes what the coarse rounding adds).
    let mixed: Float64Array = new Float64Array(n);
    for (let k = 0; k < 3 * VOL_PRESSURE_CYCLES; k++) mixed = cycle(levels, rhs, mixed, 0, f16round);
    expect(residual(mixed)).toBeLessThan(Math.max(1.5 * threeSubsteps, 2e-3));
  });
});

describe('f16round', () => {
  it('rounds like an f16 store', () => {
    expect(f16round(1)).toBe(1);
    expect(f16round(1 + 2 ** -11)).toBe(1); // tie to even
    expect(f16round(1 + 3 * 2 ** -11)).toBe(1 + 2 ** -9);
    expect(f16round(65504)).toBe(65504);
    expect(f16round(70000)).toBe(Infinity);
    expect(f16round(2 ** -24)).toBe(2 ** -24); // smallest subnormal
    expect(f16round(-0.1)).toBeCloseTo(-0.0999755859375, 12);
  });
});

describe('offered grids', () => {
  it.each(VOLUME_GRIDS.map((g) => [g.id, g] as const))('%s: hierarchy matches the buffer table', (_id, g) => {
    const levels = volPressureHierarchy(g.nx, g.ny, g.nz, [1, 1, 1], new Uint32Array(g.nx * g.ny * g.nz));
    expect(levels.length).toBeGreaterThanOrEqual(3);
    expect(levels.length).toBeLessThanOrEqual(VOL_PRESSURE_LEVELS);
    // The buffer table (levelDims) must list the levels the hierarchy builds.
    expect(levelDims(g, VOL_PRESSURE_LEVELS)).toEqual(levels.map((l) => [l.nx, l.ny, l.nz]));
  });
});
