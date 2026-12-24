import { qSat } from '../physics/params';
import type { WindVector } from '../physics/wind';
import { G_ACC, virtualTemperature } from '../analysis/theory';
import type { InstrumentSettings, ProbeDef, ProbeReading, RawRecord } from './layout';

/**
 * CPU twin of the frame passes in src/shaders/instruments.wgsl (cells,
 * columns, probes), in double precision, from fields read back to the CPU.
 * The acceptance run (scripts/tool-acceptance.mjs) checks the GPU record
 * against it; the unit tests pin it on hand-made fields.
 */
export interface CpuFields {
  dim: 2 | 3;
  n: readonly [number, number, number];
  h: readonly [number, number, number];
  /** 2 floats per cell in 2D, 4 (xyz + pad) in 3D. */
  vel: ArrayLike<number>;
  T: ArrayLike<number>;
  q: ArrayLike<number>;
  /** Solid mask, one per cell (0 fluid). */
  mask: ArrayLike<number>;
  /** First row above terrain, per ground column (x fastest, then z). */
  groundRow: ArrayLike<number>;
  tAmb: number;
  qAmb: number;
  /** Ambient wind (m/s, x east, z south); the outflow and gust front are measured relative to it. */
  wind?: WindVector;
}

export function instrumentsCpu(
  f: CpuFields,
  source: readonly [number, number, number] | null,
  s: InstrumentSettings,
  probes: readonly ProbeDef[],
): Omit<RawRecord, 'evapRaw'> {
  const [nx, ny, nz] = f.n;
  const [hx, hy, hz] = f.h;
  const stride = f.dim === 2 ? 2 : 4;
  const wx = f.wind?.x ?? 0;
  const wz = f.wind?.z ?? 0;
  const cells = nx * ny * (f.dim === 3 ? nz : 1);
  const vol = hx * hy * (f.dim === 3 ? hz : 1);
  const idx = (i: number, j: number, k: number) => (k * ny + j) * nx + i;
  const fluid = (i: number, j: number, k: number) =>
    i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < (f.dim === 3 ? nz : 1) && f.mask[idx(i, j, k)] === 0;
  const speed = (c: number) => {
    let s2 = 0;
    for (let a = 0; a < f.dim; a++) s2 += f.vel[c * stride + a]! ** 2;
    return Math.sqrt(s2);
  };

  let bad = 0, minT = Infinity, maxT = -Infinity, maxSpeed = 0, qExcess = 0, tDeficit = 0;
  for (let c = 0; c < cells; c++) {
    if (f.mask[c] !== 0) continue;
    const t = f.T[c]!, q = f.q[c]!;
    let ok = Number.isFinite(t) && Number.isFinite(q);
    for (let a = 0; a < f.dim; a++) ok &&= Number.isFinite(f.vel[c * stride + a]!);
    if (!ok) { bad++; continue; }
    minT = Math.min(minT, t);
    maxT = Math.max(maxT, t);
    maxSpeed = Math.max(maxSpeed, speed(c));
    qExcess += (q - f.qAmb) * vol;
    tDeficit += (f.tAmb - t) * vol;
  }

  const tvAmb = virtualTemperature(f.tAmb, f.qAmb);
  let coldCols = 0, sumDepth = 0, maxDepth = 0, sumBuoy = 0, outflow = 0;
  const coldFront: [number, number, number, number] = [-1, -1, -1, -1];
  const gustFront: [number, number, number, number] = [-1, -1, -1, -1];
  const columns = nx * (f.dim === 3 ? nz : 1);
  for (let fs = 0; fs < columns; fs++) {
    const i = fs % nx;
    const k = f.dim === 3 ? Math.floor(fs / nx) : 0;
    const j0 = f.groundRow[fs]!;
    if (!fluid(i, j0, k)) continue;
    const cx = (i + 0.5) * hx;
    const cz = f.dim === 3 ? (k + 0.5) * hz : 0;
    let depth = 0, buoy = 0, out = 0, gx = 0, gz = 0, gn = 0, cold = true;
    for (let j = j0; j < ny; j++) {
      if (!fluid(i, j, k)) break;
      const c = idx(i, j, k);
      const ux = f.vel[c * stride]! - wx;
      const uz = f.dim === 3 ? f.vel[c * stride + 2]! - wz : 0;
      const above = (j - j0 + 0.5) * hy;
      if (j === j0 || above < s.layerH) out = Math.max(out, Math.hypot(ux, uz));
      if (j < j0 + 2) { gx += ux; gz += uz; gn++; }
      if (cold) {
        const dtv = virtualTemperature(f.T[c]!, f.q[c]!) - tvAmb;
        if (dtv < -s.coldDtv) {
          depth += hy;
          buoy += (G_ACC * -dtv) / tvAmb * hy;
        } else {
          cold = false;
        }
      }
      if (!cold && above >= s.layerH && j >= j0 + 1) break;
    }
    outflow = Math.max(outflow, out);
    if (depth > 0) {
      coldCols++;
      sumDepth += depth;
      maxDepth = Math.max(maxDepth, depth);
      sumBuoy += buoy;
    }
    if (!source) continue;
    const dx = cx - source[0];
    const dz = f.dim === 3 ? cz - source[2] : 0;
    const r = Math.hypot(dx, dz);
    const sector = Math.abs(dx) >= Math.abs(dz) ? (dx < 0 ? 0 : 1) : dz < 0 ? 2 : 3;
    if (depth > 0) coldFront[sector] = Math.max(coldFront[sector]!, r);
    if (r > 1e-6 && gn > 0 && ((gx / gn) * dx + (gz / gn) * dz) / r > s.frontSpeed) {
      gustFront[sector] = Math.max(gustFront[sector]!, r);
    }
  }

  return {
    bad,
    minT: Number.isFinite(minT) ? minT : 1e30,
    maxT: Number.isFinite(maxT) ? maxT : -1e30,
    maxSpeed,
    qExcess,
    tDeficit,
    coldCols,
    sumDepth,
    maxDepth,
    sumBuoy,
    outflow,
    coldFront,
    gustFront,
    probes: probes.slice(0, 16).map((p) => sampleProbe(f, p, stride)),
  };
}

function sampleProbe(f: CpuFields, p: ProbeDef, stride: number): ProbeReading {
  const [nx, ny, nz] = f.n;
  const n = f.dim === 3 ? [nx, ny, nz] : [nx, ny];
  const h = f.h;
  const pos = [p.x, p.y, p.z];
  const i0: number[] = [], i1: number[] = [], fr: number[] = [];
  for (let a = 0; a < f.dim; a++) {
    const g = Math.max(0, Math.min(n[a]! - 1 - 1e-4, pos[a]! / h[a]! - 0.5));
    i0[a] = Math.floor(g);
    i1[a] = Math.min(i0[a]! + 1, n[a]! - 1);
    fr[a] = g - i0[a]!;
  }
  const idx = (c: number[]) => ((c[2] ?? 0) * ny + c[1]!) * nx + c[0]!;
  let u = 0, v = 0, w = 0, T = 0, q = 0;
  for (let c = 0; c < 1 << f.dim; c++) {
    const cc: number[] = [];
    let wt = 1;
    for (let a = 0; a < f.dim; a++) {
      const hi = (c >> a) & 1;
      cc[a] = hi ? i1[a]! : i0[a]!;
      wt *= hi ? fr[a]! : 1 - fr[a]!;
    }
    const k = idx(cc);
    u += wt * f.vel[k * stride]!;
    v += wt * f.vel[k * stride + 1]!;
    if (f.dim === 3) w += wt * f.vel[k * stride + 2]!;
    T += wt * f.T[k]!;
    q += wt * f.q[k]!;
  }
  const cell = [0, 1, 2].slice(0, f.dim).map((a) => Math.floor(pos[a]! / h[a]!));
  const inGrid = cell.every((c, a) => c >= 0 && c < n[a]!);
  return {
    u, v, w,
    speed: Math.hypot(u, v, w),
    T, q,
    rh: (100 * q) / qSat(T),
    inSolid: inGrid && f.mask[idx(cell)] !== 0,
  };
}
