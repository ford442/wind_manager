import { FROUDE_BENJAMIN, FROUDE_DEEP } from '../analysis/theory';
import type { InstrumentLog } from '../instruments/log';
import { formatValue } from './charts';

/**
 * The measured-vs-theory table: one column per scenario, then the analytic
 * estimate or reference range. Values are the latest delivered sample.
 */
export interface TableScenario {
  name: string;
  color: string;
  log: InstrumentLog;
  froudeK: number;
}

interface Row {
  label: string;
  unit: string;
  value: (s: TableScenario) => number | null;
  /** The analytic column: per scenario when it depends on its inputs. */
  theory?: (s: TableScenario) => number | string | null;
  tip?: string;
}

const f = (v: number | null | undefined, unit: string) =>
  v === null || v === undefined || !Number.isFinite(v) ? '—' : `${formatValue(v)}${unit ? ` ${unit}` : ''}`;

export function diagnosticRows(dim: 2 | 3): Row[] {
  const perM = dim === 2 ? '/m' : '';
  return [
    {
      label: 'Max cooling', unit: 'K', value: (s) => s.log.latest?.maxCooling ?? null,
      theory: (s) => s.log.latest?.wetBulbDepression ?? null,
      tip: 'Ambient minus the coldest air. Bound: the wet-bulb depression T − T_w, the coldest evaporation alone can make.',
    },
    { label: 'Cold-pool depth (mean)', unit: 'm', value: (s) => s.log.latest?.poolDepth ?? null, tip: 'Mean height of air with ΔT_v below the threshold, over the columns that have it.' },
    { label: 'Cold-pool depth (max)', unit: 'm', value: (s) => s.log.latest?.poolMaxDepth ?? null },
    {
      label: dim === 2 ? 'Cold-pool length' : 'Cold-pool area', unit: dim === 2 ? 'm' : 'm²',
      value: (s) => s.log.latest?.poolArea ?? null,
    },
    { label: "g′ in the pool", unit: 'm/s²', value: (s) => s.log.latest?.gPrime ?? null, tip: 'Depth-weighted g ΔT_v / T_v.' },
    {
      label: 'Front speed', unit: 'm/s', value: (s) => s.log.frontSpeed(),
      theory: (s) => s.log.latest?.theorySpeed ?? null,
      tip: 'Measured: least-squares slope of the cold-pool edge over the last second. Theory: U = k √(g′ h) with the mean pool depth h.',
    },
    {
      label: 'Froude number U/√(g′h)', unit: '', value: (s) => {
        const d = s.log.store.data('froude');
        return d && d.length ? d[d.length - 1] ?? null : null;
      },
      theory: () => `${FROUDE_BENJAMIN.toFixed(2)}–${FROUDE_DEEP.toFixed(2)}`,
      tip: 'Reference range: 1/√2 (Benjamin 1968, energy-conserving half-depth current) to √2 (deep ambient limit).',
    },
    { label: 'Cold-pool edge', unit: 'm', value: (s) => nonNegative(s.log.latest?.coldFrontMax) },
    { label: 'Gust front', unit: 'm', value: (s) => nonNegative(s.log.latest?.gustFrontMax), tip: 'Furthest ground column whose outward wind (over the ambient wind) exceeds the gust threshold.' },
    { label: 'Max outflow', unit: 'm/s', value: (s) => s.log.latest?.outflow ?? null, tip: 'Strongest horizontal wind in the ground layer, relative to the ambient wind.' },
    { label: 'Water evaporated', unit: `g${perM}`, value: (s) => scale(s.log.latest?.evaporated, 1e3) },
    {
      label: 'Latent heat absorbed', unit: `kJ${perM}`, value: (s) => scale(s.log.latest?.latent, 1e-3),
      tip: 'L_v × water evaporated: the energy evaporation took from the air.',
    },
    {
      label: 'Sensible heat deficit', unit: `kJ${perM}`, value: (s) => scale(s.log.latest?.heatDeficit, 1e-3),
      theory: (s) => scale(s.log.latest?.latent, 1e-3),
      tip: 'ρ c_p Σ (T_amb − T) V now in the domain. Closed-domain estimate: the latent heat absorbed (less what relaxation and the boundaries restored).',
    },
    { label: 'Vapour excess', unit: `g${perM}`, value: (s) => scale(s.log.latest?.vaporExcess, 1e3), theory: (s) => scale(s.log.latest?.evaporated, 1e3), tip: 'ρ Σ (q − q_amb) V; estimate: the water evaporated.' },
  ];
}

const nonNegative = (v: number | undefined) => (v === undefined || v < 0 ? null : v);
const scale = (v: number | undefined, k: number) => (v === undefined ? null : v * k);

export function renderDiagnosticTable(table: HTMLTableElement, dim: 2 | 3, scenarios: TableScenario[]): void {
  const rows = diagnosticRows(dim);
  const head = `<thead><tr><th></th>${scenarios
    .map((s) => `<th><span class="swatch" style="background:${s.color}"></span>${s.name}</th>`)
    .join('')}<th title="Analytic estimate or reference">Theory</th></tr></thead>`;
  const body = rows.map((r) => {
    const cells = scenarios.map((s) => `<td>${f(r.value(s), r.unit)}</td>`).join('');
    const theories = r.theory
      ? scenarios.map((s) => { const t = r.theory!(s); return typeof t === 'string' ? t : f(t, r.unit); })
      : [];
    // A shared estimate once; otherwise one line per scenario, named.
    const th = theories.every((t) => t === theories[0])
      ? theories[0] ?? ''
      : theories.map((t, i) => `${scenarios[i]!.name} ${t}`).join('<br>');
    return `<tr${r.tip ? ` title="${r.tip.replace(/"/g, '&quot;')}"` : ''}><th>${r.label}</th>${cells}<td class="theory">${th}</td></tr>`;
  }).join('');
  table.innerHTML = `${head}<tbody>${body}</tbody>`;
}
