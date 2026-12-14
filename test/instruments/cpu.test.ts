// The CPU twin of the instruments shader on hand-made fields: a cold pool of
// known shape, an outflow and a probe between cell centres.
import { describe, expect, it } from 'vitest';
import { instrumentsCpu, type CpuFields } from '../../src/instruments/cpu';
import { deriveDiagnostics } from '../../src/instruments/derive';
import { DEFAULT_INSTRUMENT_SETTINGS, SCALE_Q } from '../../src/instruments/layout';
import { G_ACC, virtualTemperature, wetBulb } from '../../src/analysis/theory';
import { InstrumentLog } from '../../src/instruments/log';
import { PHYS } from '../../src/physics/constants';
import { qSat } from '../../src/physics/params';

const NX = 20;
const NY = 10;
const H = 0.25;
const T_AMB = 30;

/** A 2D slice: ground row 1 (row 0 solid), a cold pool 4 cells deep for x < 2 m, outflow +x 2 m/s at the ground. */
function slice(): CpuFields {
  const n = NX * NY;
  const vel = new Float32Array(n * 2);
  const T = new Float32Array(n).fill(T_AMB);
  const q = new Float32Array(n).fill(0.005);
  const mask = new Float32Array(n);
  for (let i = 0; i < NX; i++) mask[i] = 1;
  for (let i = 0; i < NX; i++) {
    const x = (i + 0.5) * H;
    for (let j = 1; j < NY; j++) {
      const c = j * NX + i;
      if (x < 2 && j <= 4) T[c] = T_AMB - 2;
      if (j === 1) vel[c * 2] = x < 3 ? 2 : 0;
    }
  }
  return { dim: 2, n: [NX, NY, 1], h: [H, H, 1], vel, T, q, mask, groundRow: new Uint32Array(NX).fill(1), tAmb: T_AMB, qAmb: 0.005 };
}

describe('instrumentsCpu', () => {
  it('measures the cold pool, outflow and fronts', () => {
    const f = slice();
    const r = instrumentsCpu(f, [0.1, 0.5, 0], DEFAULT_INSTRUMENT_SETTINGS, []);
    expect(r.bad).toBe(0);
    expect(r.minT).toBeCloseTo(T_AMB - 2, 5);
    expect(r.maxT).toBeCloseTo(T_AMB, 5);
    expect(r.coldCols).toBe(8); // x < 2 m: 8 columns of 0.25 m
    expect(r.sumDepth).toBeCloseTo(8 * 4 * H, 6);
    expect(r.maxDepth).toBeCloseTo(4 * H, 6);
    const tv = virtualTemperature(T_AMB, 0.005);
    const dtv = tv - virtualTemperature(T_AMB - 2, 0.005);
    expect(r.sumBuoy).toBeCloseTo(8 * 4 * H * (G_ACC * dtv) / tv, 4);
    expect(r.outflow).toBeCloseTo(2, 6);
    // Cold-pool edge: the last cold column centre (1.875 m) from the source at 0.1 m.
    expect(r.coldFront[1]).toBeCloseTo(1.875 - 0.1, 6);
    // Gust front: outward ground wind > 0.15 m/s up to x = 2.875 m (+x); no
    // column centre lies on the −x side of the source.
    expect(r.gustFront[1]).toBeCloseTo(2.875 - 0.1, 6);
    expect(r.gustFront[0]).toBe(-1);
    expect(r.tDeficit).toBeCloseTo(8 * 4 * 2 * H * H, 4);
    expect(Math.abs(r.qExcess)).toBeLessThan(1e-8); // float32 q vs the double q_amb
  });

  it('interpolates probes between cell centres and flags solids', () => {
    const f = slice();
    const r = instrumentsCpu(f, null, DEFAULT_INSTRUMENT_SETTINGS, [
      { id: 'a', kind: 'anemometer', x: 3.0, y: 0.375, z: 0 }, // between columns 11 and 12 at the row-1 centre
      { id: 'b', kind: 'thermometer', x: 1.0, y: 0.1, z: 0 }, // inside the solid ground row
    ]);
    const a = r.probes[0]!;
    // Columns 11 (x = 2.875, u = 2) and 12 (x = 3.125, u = 0), halfway.
    expect(a.u).toBeCloseTo(1, 6);
    expect(a.speed).toBeCloseTo(1, 6);
    expect(a.T).toBeCloseTo(T_AMB, 6);
    expect(a.rh).toBeCloseTo((100 * 0.005) / qSat(T_AMB), 4);
    expect(a.inSolid).toBe(false);
    expect(r.probes[1]!.inSolid).toBe(true);
    expect(r.coldFront).toEqual([-1, -1, -1, -1]);
  });

  it('counts non-finite cells instead of folding them in', () => {
    const f = slice();
    (f.T as Float32Array)[NX * 5 + 3] = Number.NaN;
    const r = instrumentsCpu(f, null, DEFAULT_INSTRUMENT_SETTINGS, []);
    expect(r.bad).toBe(1);
    expect(Number.isFinite(r.minT)).toBe(true);
  });
});

describe('deriveDiagnostics', () => {
  it('turns the record into pool depth, g′, theory speed and budgets', () => {
    const r = { ...instrumentsCpu(slice(), [0.1, 0.5, 0], DEFAULT_INSTRUMENT_SETTINGS, []), evapRaw: 2 * SCALE_Q };
    const d = deriveDiagnostics(r, { dim: 2, cellVolume: H * H, columnArea: H, tAmb: T_AMB, rhAmb: 20, froudeK: 0.7 });
    expect(d.poolDepth).toBeCloseTo(1, 6);
    expect(d.poolArea).toBeCloseTo(2, 6);
    const tv = virtualTemperature(T_AMB, 0.005);
    const gp = (G_ACC * (tv - virtualTemperature(T_AMB - 2, 0.005))) / tv;
    expect(d.gPrime).toBeCloseTo(gp, 4);
    expect(d.theorySpeed).toBeCloseTo(0.7 * Math.sqrt(gp * 1), 4);
    expect(d.maxCooling).toBeCloseTo(2, 5);
    expect(d.wetBulbDepression).toBeCloseTo(T_AMB - wetBulb(T_AMB, 20), 9);
    // 2 (kg/kg)·cell summed → ρ V · 2 kg.
    expect(d.evaporated).toBeCloseTo(PHYS.RHO_AIR * H * H * 2, 9);
    expect(d.latent).toBeCloseTo(d.evaporated * PHYS.L_VAP, 6);
    expect(d.heatDeficit).toBeCloseTo(PHYS.RHO_AIR * PHYS.CP_AIR * r.tDeficit, 3);
    expect(d.coldFrontMax).toBeCloseTo(1.775, 6);
  });
});

describe('InstrumentLog', () => {
  it('fits the front speed over the stored front positions', () => {
    const log = new InstrumentLog(2, () => 0.7);
    log.setProbes([{ id: 'p1', kind: 'anemometer', x: 1, y: 0.5, z: 0 }]);
    const base = deriveDiagnostics(
      { ...instrumentsCpu(slice(), [0.1, 0.5, 0], DEFAULT_INSTRUMENT_SETTINGS, [{ id: 'p1', kind: 'anemometer', x: 1, y: 0.5, z: 0 }]), evapRaw: 0 },
      { dim: 2, cellVolume: H * H, columnArea: H, tAmb: T_AMB, rhAmb: 20, froudeK: 0.7 },
    );
    for (let k = 0; k <= 120; k++) {
      const t = k / 60;
      log.add(t, k, { ...base, coldFrontMax: 1 + 1.5 * t });
    }
    expect(log.frontSpeed()).toBeCloseTo(1.5, 9);
    const fr = log.store.data('froude')!;
    expect(fr[fr.length - 1]).toBeCloseTo(1.5 / Math.sqrt(base.gPrime * base.poolDepth), 9);
    expect(log.store.data('front_speed_m_s')![0]).toBeNull();
    expect(log.store.data('p1_speed_m_s')!.every((v) => v === base.probes[0]!.speed)).toBe(true);
    // Removing the probe drops its columns.
    log.setProbes([]);
    expect(log.store.has('p1_speed_m_s')).toBe(false);
  });
});
