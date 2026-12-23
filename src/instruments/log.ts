import { SeriesStore, type Cell, type ColumnSpec } from '../analysis/series';
import { slope } from '../analysis/theory';
import type { Diagnostics } from './derive';
import type { ProbeDef } from './layout';

/** Sim seconds of front positions the front speed is fitted over. */
export const FRONT_WINDOW = 1.0;

const SECTOR_KEYS = ['mx', 'px', 'mz', 'pz'] as const;
const SECTOR_LABELS = ['−x', '+x', '−z', '+z'] as const;

/** The diagnostic columns of an app (the slice's budgets are per metre of depth). */
export function diagnosticColumns(dim: 2 | 3): ColumnSpec[] {
  const perM = dim === 2 ? '/m' : '';
  const k = dim === 2 ? '_per_m' : '';
  const sectors = dim === 2 ? 2 : 4;
  const front = (kind: 'cold' | 'gust', name: string): ColumnSpec[] => [
    { key: `${kind}_front_m`, label: `${name} (furthest)`, unit: 'm' },
    ...SECTOR_KEYS.slice(0, sectors).map((s, i) => ({
      key: `${kind}_front_${s}_m`, label: `${name} ${SECTOR_LABELS[i]}`, unit: 'm',
    })),
  ];
  return [
    { key: 'finite', label: 'fields finite', unit: '1/0' },
    { key: 'min_T_C', label: 'min T', unit: '°C' },
    { key: 'max_T_C', label: 'max T', unit: '°C' },
    { key: 'max_speed_m_s', label: 'max |u|', unit: 'm/s' },
    { key: 'max_cooling_K', label: 'max cooling', unit: 'K' },
    { key: 'wet_bulb_depression_K', label: 'wet-bulb depression (theory)', unit: 'K' },
    { key: 'outflow_m_s', label: 'max outflow (ground layer)', unit: 'm/s' },
    { key: 'pool_depth_m', label: 'cold-pool depth (mean)', unit: 'm' },
    { key: 'pool_max_depth_m', label: 'cold-pool depth (max)', unit: 'm' },
    dim === 2
      ? { key: 'pool_length_m', label: 'cold-pool length', unit: 'm' }
      : { key: 'pool_area_m2', label: 'cold-pool area', unit: 'm²' },
    { key: 'g_prime_m_s2', label: "g′ in the pool", unit: 'm/s²' },
    ...front('cold', 'cold-pool edge'),
    ...front('gust', 'gust front'),
    { key: 'front_speed_m_s', label: 'front speed (measured)', unit: 'm/s' },
    { key: 'theory_speed_m_s', label: "k√(g′h) (theory)", unit: 'm/s' },
    { key: 'froude', label: "Fr = U/√(g′h)", unit: '' },
    { key: `evaporated_g${k}`, label: 'water evaporated', unit: `g${perM}` },
    { key: `latent_kJ${k}`, label: 'latent heat absorbed', unit: `kJ${perM}` },
    { key: `heat_deficit_kJ${k}`, label: 'heat deficit in domain', unit: `kJ${perM}` },
    { key: `vapor_excess_g${k}`, label: 'vapour excess in domain', unit: `g${perM}` },
  ];
}

export type ProbeQuantity = 'speed' | 'u' | 'v' | 'w' | 'T' | 'RH' | 'q';

export const PROBE_QUANTITIES: Record<ProbeQuantity, { suffix: string; label: string; unit: string }> = {
  speed: { suffix: 'speed_m_s', label: '|u|', unit: 'm/s' },
  u: { suffix: 'u_m_s', label: 'u', unit: 'm/s' },
  v: { suffix: 'v_m_s', label: 'v', unit: 'm/s' },
  w: { suffix: 'w_m_s', label: 'w', unit: 'm/s' },
  T: { suffix: 'T_C', label: 'T', unit: '°C' },
  RH: { suffix: 'RH_pct', label: 'RH', unit: '%' },
  q: { suffix: 'q_g_kg', label: 'q', unit: 'g/kg' },
};

export const isProbeQuantity = (v: string): v is ProbeQuantity => Object.hasOwn(PROBE_QUANTITIES, v);

export function probeQuantities(dim: 2 | 3): ProbeQuantity[] {
  return dim === 2 ? ['speed', 'u', 'v', 'T', 'RH', 'q'] : ['speed', 'u', 'v', 'w', 'T', 'RH', 'q'];
}

export function probeKey(p: Pick<ProbeDef, 'id'>, q: ProbeQuantity): string {
  return `${p.id}_${PROBE_QUANTITIES[q].suffix}`;
}

/** The headline quantity of each probe kind. */
export function primaryQuantity(p: ProbeDef): ProbeQuantity {
  return p.kind === 'anemometer' ? 'speed' : p.kind === 'thermometer' ? 'T' : 'RH';
}

const front = (v: number): Cell => (v >= 0 ? v : null);

/**
 * One scenario's measurements: each delivered sample becomes a row of
 * {@link SeriesStore}; the front speed is fitted over the stored cold-pool
 * edge positions as the row arrives, so the chart, the table and the CSV all
 * read the same value.
 */
export class InstrumentLog {
  readonly store = new SeriesStore();
  latest: Diagnostics | null = null;
  private probes: ProbeDef[] = [];
  private readonly evapKey: string;

  constructor(readonly dim: 2 | 3, readonly froudeK: () => number) {
    for (const c of diagnosticColumns(dim)) this.store.ensure(c);
    this.evapKey = dim === 2 ? '_per_m' : '';
  }

  /** Track `probes`: new ones get columns (null before now), removed ones lose theirs. */
  setProbes(probes: readonly ProbeDef[]): void {
    const keep = new Set(probes.map((p) => p.id));
    for (const p of this.probes) {
      if (keep.has(p.id)) continue;
      for (const q of probeQuantities(this.dim)) this.store.remove(probeKey(p, q));
    }
    this.probes = probes.map((p) => ({ ...p }));
    probes.forEach((p, i) => {
      for (const q of probeQuantities(this.dim)) {
        const meta = PROBE_QUANTITIES[q];
        this.store.ensure({ key: probeKey(p, q), label: `P${i + 1} ${p.kind} ${meta.label}`, unit: meta.unit });
      }
    });
  }

  add(time: number, frame: number, d: Diagnostics): void {
    this.latest = d;
    const k = this.evapKey;
    const row: Record<string, Cell> = {
      finite: d.finite ? 1 : 0,
      min_T_C: d.minT,
      max_T_C: d.maxT,
      max_speed_m_s: d.maxSpeed,
      max_cooling_K: d.maxCooling,
      wet_bulb_depression_K: d.wetBulbDepression,
      outflow_m_s: d.outflow,
      pool_depth_m: d.poolDepth,
      pool_max_depth_m: d.poolMaxDepth,
      [this.dim === 2 ? 'pool_length_m' : 'pool_area_m2']: d.poolArea,
      g_prime_m_s2: d.gPrime,
      cold_front_m: front(d.coldFrontMax),
      gust_front_m: front(d.gustFrontMax),
      theory_speed_m_s: d.theorySpeed,
      [`evaporated_g${k}`]: d.evaporated * 1e3,
      [`latent_kJ${k}`]: d.latent * 1e-3,
      [`heat_deficit_kJ${k}`]: d.heatDeficit * 1e-3,
      [`vapor_excess_g${k}`]: d.vaporExcess * 1e3,
    };
    const sectors = this.dim === 2 ? 2 : 4;
    for (let s = 0; s < sectors; s++) {
      row[`cold_front_${SECTOR_KEYS[s]}_m`] = front(d.coldFront[s]!);
      row[`gust_front_${SECTOR_KEYS[s]}_m`] = front(d.gustFront[s]!);
    }
    this.probes.forEach((p, i) => {
      const r = d.probes[i];
      if (!r) return;
      const values: Record<ProbeQuantity, number> = { speed: r.speed, u: r.u, v: r.v, w: r.w, T: r.T, RH: r.rh, q: r.q * 1e3 };
      for (const q of probeQuantities(this.dim)) row[probeKey(p, q)] = values[q];
    });
    this.store.push(time, frame, row);

    const u = slope(this.store.time, this.store.data('cold_front_m')!, FRONT_WINDOW);
    const gh = d.gPrime * d.poolDepth;
    this.store.setLast('front_speed_m_s', u);
    this.store.setLast('froude', u !== null && gh > 0 ? u / Math.sqrt(gh) : null);
  }

  /** The measured front speed of the last row (null until the fit has a window). */
  frontSpeed(): number | null {
    const d = this.store.data('front_speed_m_s');
    return d && d.length ? d[d.length - 1] ?? null : null;
  }

  clear(): void {
    this.store.clear();
    this.latest = null;
  }
}
