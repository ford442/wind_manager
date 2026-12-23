// CPU numerical checks of the topology uploaded to WGSL; no solve runs on the CPU in the app.
import { describe, expect, it } from 'vitest';
import {
  PRESSURE_COARSE_SMOOTHS,
  PRESSURE_OMEGA,
  PRESSURE_CYCLES_DEFAULT,
  PRESSURE_SMOOTHS,
  pressureHierarchy,
  divergenceField,
  projectedDivergence,
  sideFlux,
  type PressureGrid,
} from '../../src/sim/pressure';
import { at, maxAbs } from '../helpers';

// Node layout (PRESSURE_NODE_BYTES = 32): 4 edge weights, diagonal, fluid flag, 2 pad.
const W = 8;
const DIAG = 4;
const FLUID = 5;
const OFFSETS = (level: PressureGrid) => [1, level.nx, 2, 2 * level.nx];

/** A·p exactly as pressure_smooth applies it (positive-direction edges on the lower node). */
function matrix(level: PressureGrid, p: Float64Array): Float64Array {
  const a = new Float32Array(level.nodes);
  const n = level.nx * level.ny;
  const result = Float64Array.from(p, (v, k) => at(a, k * W + DIAG) * v);
  const offsets = OFFSETS(level);
  for (let k = 0; k < n; k++) {
    for (let d = 0; d < 4; d++) {
      const w = at(a, k * W + d);
      if (!w) continue;
      const j = k + at(offsets, d);
      result[k] = at(result, k) - w * at(p, j);
      result[j] = at(result, j) - w * at(p, k);
    }
  }
  return result;
}

function smooth(level: PressureGrid, b: Float64Array, p: Float64Array, count: number): Float64Array {
  const a = new Float32Array(level.nodes);
  const flags = new Uint32Array(level.nodes);
  for (let it = 0; it < count; it++) {
    const ap = matrix(level, p);
    p = Float64Array.from(p, (v, k) =>
      at(flags, k * W + FLUID) && at(a, k * W + DIAG) > 0
        ? v + PRESSURE_OMEGA * (at(b, k) - at(ap, k)) / at(a, k * W + DIAG)
        : 0);
  }
  return p;
}

/** Fine → coarse parent index: the four parity subgrids of the centred stencil stay separate. */
const parentOf = (fine: PressureGrid, coarse: PressureGrid) => {
  const axis = (x: number) => 2 * Math.floor(x / 4) + x % 2;
  return (k: number) => axis(Math.floor(k / fine.nx)) * coarse.nx + axis(k % fine.nx);
};

function cycle(levels: PressureGrid[], b: Float64Array, p: Float64Array, index = 0): Float64Array {
  const level = at(levels, index);
  if (index === levels.length - 1) return smooth(level, b, p, PRESSURE_COARSE_SMOOTHS);
  p = smooth(level, b, p, PRESSURE_SMOOTHS);
  const ap = matrix(level, p);
  const coarse = at(levels, index + 1);
  const restricted = new Float64Array(coarse.nx * coarse.ny);
  const parent = parentOf(level, coarse);
  const active = new Uint32Array(level.nodes);
  for (let k = 0; k < b.length; k++) {
    if (at(active, k * W + FLUID)) restricted[parent(k)] = at(restricted, parent(k)) + at(b, k) - at(ap, k);
  }
  const correction = cycle(levels, restricted, new Float64Array(restricted.length), index + 1);
  for (let k = 0; k < p.length; k++) p[k] = at(p, k) + at(correction, parent(k));
  return smooth(level, b, p, PRESSURE_SMOOTHS);
}

/** The previous solver: 30 five-point Jacobi sweeps. */
function legacyJacobi(b: Float64Array, solid: Uint32Array, nx: number, ny: number): Float64Array {
  let p = new Float64Array(nx * ny);
  const neighbours = [[1, 0], [-1, 0], [0, 1], [0, -1]] as const;
  for (let it = 0; it < 30; it++) {
    const out = new Float64Array(p.length);
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const k = y * nx + x;
        if (solid[k]) continue;
        let sum = at(b, k);
        for (const [dx, dy] of neighbours) {
          const xx = x + dx, yy = y + dy;
          if (yy >= ny) continue;
          sum += xx < 0 || xx >= nx || yy < 0 || solid[yy * nx + xx] ? at(p, k) : at(p, yy * nx + xx);
        }
        out[k] = sum / 4;
      }
    }
    p = out;
  }
  return p;
}

// Exact transpose pair used by divergence/project, including walls and open top.
function gradient(p: Float64Array, solid: Uint32Array, nx: number, ny: number, h = 1): Float32Array {
  const fluid = (x: number, y: number) => x >= 0 && x < nx && y >= 0 && y < ny && !solid[y * nx + x];
  const v = new Float32Array(nx * ny * 2);
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const k = y * nx + x;
      if (!fluid(x, y)) continue;
      if ((x === 0 || fluid(x - 1, y)) && (x === nx - 1 || fluid(x + 1, y))) {
        v[2 * k] = (at(p, y * nx + Math.min(nx - 1, x + 1)) - at(p, y * nx + Math.max(0, x - 1))) / (2 * h);
      }
      if (y > 0 && fluid(x, y - 1) && (y === ny - 1 || fluid(x, y + 1))) {
        v[2 * k + 1] = ((y === ny - 1 ? 0 : at(p, k + nx)) - at(p, k - nx)) / (2 * h);
      }
    }
  }
  return v;
}

describe('pressure smoothing counts', () => {
  it('finish in p0 (even)', () => {
    expect(PRESSURE_SMOOTHS % 2).toBe(0);
    expect(PRESSURE_COARSE_SMOOTHS % 2).toBe(0);
  });
});

describe.each([{ obstacles: false, name: 'all-fluid' }, { obstacles: true, name: 'obstacles' }])(
  'pressure operator, $name',
  ({ obstacles }) => {
    const nx = 128, ny = 64, n = nx * ny;
    const solid = new Uint32Array(n);
    if (obstacles) {
      // House plus a one-cell trunk; neither restriction nor correction may bridge them.
      for (let y = 0; y < 24; y++) for (let x = 38; x < 53; x++) solid[y * nx + x] = 1;
      for (let y = 0; y < 18; y++) solid[y * nx + 85] = 2;
    }
    const levels = pressureHierarchy(nx, ny, solid);
    const fine = at(levels, 0);
    const flags = new Uint32Array(fine.nodes);
    const fluidField = (f: (k: number) => number) =>
      Float64Array.from({ length: n }, (_, k) => (at(flags, k * W + FLUID) ? f(k) : 0));

    it('builds three even-sized levels', () => {
      expect(levels).toHaveLength(3);
      for (const l of levels) expect((l.nx % 2) + (l.ny % 2)).toBe(0);
    });

    it('A equals GᵀG, including walls', () => {
      const p = fluidField((k) => Math.sin(k * 1.7) + Math.cos(k * 0.3));
      const ap = matrix(fine, p);
      const gp = gradient(p, solid, nx, ny);
      const energy = p.reduce((sum, v, k) => sum + v * at(ap, k), 0);
      const gradEnergy = gp.reduce((sum, v) => sum + v * v, 0);
      expect(Math.abs(energy - gradEnergy)).toBeLessThan(1e-3);
    });

    it('coarse levels are Galerkin (Pᵀ A P)', () => {
      for (let i = 0; i < levels.length - 1; i++) {
        const f = at(levels, i), coarse = at(levels, i + 1);
        const active = new Uint32Array(coarse.nodes);
        const cp = Float64Array.from({ length: coarse.nx * coarse.ny }, (_, k) =>
          at(active, k * W + FLUID) ? Math.sin(k * 0.7) : 0);
        const parent = parentOf(f, coarse);
        const prolong = Float64Array.from({ length: f.nx * f.ny }, (_, k) => at(cp, parent(k)));
        const afp = matrix(f, prolong);
        const rap = new Float64Array(cp.length);
        for (let k = 0; k < afp.length; k++) {
          if (at(active, parent(k) * W + FLUID)) rap[parent(k)] = at(rap, parent(k)) + at(afp, k);
        }
        const ac = matrix(coarse, cp);
        expect(maxAbs(ac.map((v, k) => v - at(rap, k)))).toBeLessThan(1e-10);
      }
    });

    it('V-cycles beat the previous 30-iteration solve and respect walls', () => {
      // Smooth, gust-scale error: the slow mode of the previous fixed Jacobi solve.
      const exact = fluidField((k) =>
        Math.cos((k % nx) * Math.PI / nx) * Math.cos(Math.floor(k / nx) * Math.PI / (2 * ny)));
      const b = matrix(fine, exact);
      let mg: Float64Array = new Float64Array(n);
      for (let c = 0; c < PRESSURE_CYCLES_DEFAULT; c++) mg = cycle(levels, b, mg);
      const jacobi = legacyJacobi(b, solid, nx, ny);
      const residual = (p: Float64Array) => maxAbs(matrix(fine, p).map((v, k) => at(b, k) - v));
      expect(residual(mg)).toBeLessThan(residual(jacobi));

      const error = Float64Array.from(exact, (v, k) => v - at(mg, k));
      const velocity = gradient(error, solid, nx, ny);
      const divergence = projectedDivergence(velocity, solid, nx, ny, 1);
      // Reports the actual projected divergence.
      expect(Math.abs(divergence - residual(mg))).toBeLessThan(1e-7);
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const k = y * nx + x;
          const u = at(velocity, 2 * k), v = at(velocity, 2 * k + 1);
          if (solid[k]) expect(Math.abs(u) + Math.abs(v)).toBe(0);
          if ((x > 0 && solid[k - 1]) || (x + 1 < nx && solid[k + 1])) expect(u).toBe(0);
          if (y === 0 || (y > 0 && solid[k - nx]) || (y + 1 < ny && solid[k + nx])) expect(v).toBe(0);
        }
      }
    });
  },
);

describe('pressureHierarchy sizes', () => {
  it.each([[512, 128], [504, 72], [64, 64]] as const)('%i × %i builds three even levels', (nx, ny) => {
    const levels = pressureHierarchy(nx, ny, new Uint32Array(nx * ny));
    expect(levels).toHaveLength(3);
    expect(levels.every((l) => l.nx % 2 === 0 && l.ny % 2 === 0)).toBe(true);
  });
});

describe('projectedDivergence', () => {
  it('is zero for a zero velocity field', () => {
    expect(projectedDivergence(new Float32Array(16 * 16 * 2), new Uint32Array(16 * 16), 16, 16, 0.1)).toBe(0);
  });
});

describe('ambient wind through the slice sides', () => {
  const nx = 64, ny = 32, W_X = 3;
  const terrain = (profile: 'flat' | 'step') => {
    const solid = new Uint32Array(nx * ny);
    // 'step': the right half stands 5 cells higher, so the side columns differ.
    if (profile === 'step') {
      for (let y = 0; y < 5; y++) for (let x = nx / 2; x < nx; x++) solid[y * nx + x] = 1;
    }
    return solid;
  };
  const uniform = (solid: Uint32Array, u: number) => {
    const v = new Float32Array(nx * ny * 2);
    for (let k = 0; k < nx * ny; k++) if (!solid[k]) v[2 * k] = u;
    return v;
  };
  const freeX = (solid: Uint32Array) => (x: number, y: number) => {
    const fluid = (i: number) => i >= 0 && i < nx && !solid[y * nx + i];
    return fluid(x) && (x === 0 || fluid(x - 1)) && (x === nx - 1 || fluid(x + 1));
  };

  it('leaves a uniform wind over flat ground divergence-free, either way', () => {
    const solid = terrain('flat');
    for (const w of [W_X, -W_X]) {
      expect(projectedDivergence(uniform(solid, w), solid, nx, ny, 0.25, w)).toBeLessThan(1e-12);
      // Without the wind's side flux the same field reads as sources and sinks.
      expect(projectedDivergence(uniform(solid, w), solid, nx, ny, 0.25)).toBeGreaterThan(1);
    }
  });

  it('is unchanged in calm air', () => {
    const solid = terrain('step');
    const v = uniform(solid, 0.7);
    expect(divergenceField(v, solid, nx, ny, 0.25, 0)).toEqual(divergenceField(v, solid, nx, ny, 0.25));
  });

  it.each([W_X, -W_X])('carries out what it carries in where the side columns differ (%d m/s)', (w) => {
    const free = freeX(terrain('step'));
    for (const parity of [0, 1]) {
      let left = 0, right = 0;
      for (let y = parity; y < ny; y += 2) {
        if (free(0, y)) left += sideFlux(free, nx, ny, w, 0, y);
        if (free(nx - 1, y)) right += sideFlux(free, nx, ny, w, nx - 1, y);
      }
      expect(right).toBeCloseTo(left, 12);
    }
    // The upwind side blows at exactly the ambient wind.
    expect(sideFlux(free, nx, ny, w, w > 0 ? 0 : nx - 1, ny - 1)).toBe(w);
  });

  it.each(['flat', 'step'] as const)('projects a gust on the wind to divergence-free (%s ground)', (profile) => {
    const solid = terrain(profile);
    const h = 1;
    const levels = pressureHierarchy(nx, ny, solid);
    const v = uniform(solid, W_X);
    // A blob of extra upward and forward motion in the middle of the domain.
    for (let y = 8; y < 16; y++) {
      for (let x = 20; x < 28; x++) {
        v[2 * (y * nx + x)] = W_X + 1;
        v[2 * (y * nx + x) + 1] = 0.5;
      }
    }
    const rhs = divergenceField(v, solid, nx, ny, h, W_X).map((d) => d * h * h);
    let p: Float64Array = new Float64Array(nx * ny);
    for (let c = 0; c < 40; c++) p = cycle(levels, rhs, p);
    const gp = gradient(p, solid, nx, ny);
    const out = Float32Array.from(v, (u, i) => u - at(gp, i) * (1 / h));
    const before = projectedDivergence(v, solid, nx, ny, h, W_X);
    // The odd rows are closed at the top: only a compatible right-hand side
    // (what goes in comes out) can be solved there.
    expect(projectedDivergence(out, solid, nx, ny, h, W_X)).toBeLessThan(before * 1e-3);
  });
});
