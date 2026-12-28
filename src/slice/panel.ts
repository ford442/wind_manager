import { randomSeed, sanitizeSeed } from '../sim/seed';
import { isProbeKind, type ProbeKind } from '../instruments/layout';
import { PROBE_QUANTITIES, isProbeQuantity, primaryQuantity, probeKey, probeQuantities, type ProbeQuantity } from '../instruments/log';
import { LiveChart, PROBE_COLORS, alignTables, type ChartData, type LineSpec } from '../tool/charts';
import { renderDiagnosticTable } from '../tool/diagTable';
import { bindInstrumentSettings } from '../tool/instrumentSettings';
import { renderProbeChips, renderSliceMarkers } from '../tool/probesUi';
import { setupWeatherImport } from '../tool/weatherUi';
import { syncControlsUI } from '../ui/controls';
import { canvasToWorld } from '../ui/emitter';
import { $, $button, $input, $select, $table, setText } from '../ui/dom';
import type { ScenarioId } from './gpu';
import type { ScenarioControl } from './scenarios';
import type { SliceSession } from './session';

/**
 * The slice's measure & compare panel: the A/B controls, probes, the charts and
 * the diagnostics table, instrument settings, the run seed and weather import.
 */
export interface SlicePanel {
  /** Redraw the charts, the table and the sample count. */
  refresh: () => void;
  renderMarkers: () => void;
  syncSeed: () => void;
  /** What a chart draws now: its line labels and `[x, ...lines]` (alignment gaps as null). */
  chart: (name: ChartName) => { labels: string[]; data: (number | null)[][] };
  setProbeQuantity: (q: ProbeQuantity) => void;
}

export type ChartName = 'front' | 'speed' | 'probes' | 'budget';

export function setupSlicePanel(
  session: SliceSession,
  deps: {
    canvases: Record<ScenarioId, HTMLCanvasElement>;
    wraps: Record<ScenarioId, HTMLElement>;
    scenarios: ScenarioControl;
    notifyShare: () => void;
  },
): SlicePanel {
  const { params, probes, settings } = session;
  const { wraps, scenarios, notifyShare } = deps;

  const charts: Record<ChartName, LiveChart> = {
    front: new LiveChart($('chart-front'), 'Cold-pool edge — and gust front, dashed — from the source', 'm'),
    speed: new LiveChart($('chart-speed'), 'Front speed — and k√(g′h), dashed', 'm/s'),
    probes: new LiveChart($('chart-probes'), 'Probes', ''),
    budget: new LiveChart($('chart-budget'), 'Water evaporated — and vapour excess, dashed', 'g/m'),
  };
  const probeQuantity = $select('probe-quantity');
  for (const q of probeQuantities(2)) {
    const m = PROBE_QUANTITIES[q];
    probeQuantity.add(new Option(`Probes: ${m.label} (${m.unit})`, q));
  }
  probeQuantity.addEventListener('change', () => refresh());

  /** Two measures of each running scenario on one chart: solid and dashed, in the scenario's color. */
  function pairChart(chart: LiveChart, solid: string, dashed: string, solidName: string, dashedName: string): void {
    const ids = session.active();
    const lines: LineSpec[] = [];
    const tables: ChartData[] = [];
    for (const id of ids) {
      const { log, color } = session.scenarios[id];
      const st = log.store;
      const pre = ids.length > 1 ? `${id} ` : '';
      lines.push({ label: `${pre}${solidName}`, color });
      lines.push({ label: `${pre}${dashedName}`, color, dash: true });
      tables.push([st.time, st.data(solid)!, st.data(dashed)!]);
    }
    chart.update(lines, alignTables(tables));
  }

  function refreshProbeChart(): void {
    const q = probeQuantity.value;
    if (!isProbeQuantity(q)) return;
    const ids = session.active();
    const shown = probes.list.slice(0, PROBE_COLORS.length);
    const lines: LineSpec[] = [];
    const tables: ChartData[] = [];
    for (const id of ids) {
      const st = session.scenarios[id].log.store;
      const cols = shown.map((p) => st.data(probeKey(p, q)) ?? []);
      shown.forEach((p, i) => lines.push({
        label: `${p.id.toUpperCase()}${ids.length > 1 ? ` ${id}` : ''}`,
        color: PROBE_COLORS[i]!,
        dash: id === 'B',
      }));
      tables.push([st.time, ...cols]);
    }
    charts.probes.update(lines, alignTables(tables), PROBE_QUANTITIES[q].unit);
  }

  function refresh(): void {
    pairChart(charts.front, 'cold_front_m', 'gust_front_m', 'cold-pool edge', 'gust front');
    pairChart(charts.speed, 'front_speed_m_s', 'theory_speed_m_s', 'measured', 'k√(g′h)');
    pairChart(charts.budget, 'evaporated_g_per_m', 'vapor_excess_g_per_m', 'evaporated', 'vapour excess');
    refreshProbeChart();
    renderDiagnosticTable($table('diag-table'), 2, session.active().map((id) => ({
      name: id, color: session.scenarios[id].color, log: session.scenarios[id].log, froudeK: settings.froudeK,
    })));
    const dropped = session.active().reduce((n, id) => n + (session.gpuOf(id)?.instruments.dropped ?? 0), 0);
    setText('inst-status', `${session.scenarios.A.log.store.length.toLocaleString()} samples` +
      (dropped ? ` · ${dropped} frames not sampled (readback busy)` : '') +
      ' · per metre of slice depth where marked /m · hover a row for its definition');
  }

  // Scenarios
  const abToggle = $input('ab-toggle');
  abToggle.addEventListener('change', () => void scenarios.setCompare(abToggle.checked));
  $button('edit-a').addEventListener('click', () => scenarios.setEditing('A'));
  $button('edit-b').addEventListener('click', () => scenarios.setEditing('B'));
  $button('ab-copy').addEventListener('click', () => scenarios.copyToOther());
  wraps.A.classList.add('editing');

  // Probes
  let placing: ProbeKind | null = null;
  function setPlacing(kind: ProbeKind | null): void {
    placing = kind;
    $button('probe-place').classList.toggle('active', kind !== null);
    for (const w of [wraps.A, wraps.B]) w.classList.toggle('placing', kind !== null);
  }
  $button('probe-place').addEventListener('click', () => {
    const kind = $select('probe-kind').value;
    setPlacing(placing || !isProbeKind(kind) ? null : kind);
  });
  $button('probe-clear').addEventListener('click', () => probes.clear());
  // Clicking the other scenario's canvas edits that one; while placing a probe
  // the click places it instead of reaching the emitter interaction (capture
  // phase, on the canvas's wrapper).
  for (const id of ['A', 'B'] as const) {
    wraps[id].addEventListener('pointerdown', (e) => {
      if (placing) {
        e.stopPropagation();
        e.preventDefault();
        const pos = canvasToWorld(e.clientX, e.clientY, deps.canvases[id], session.paramsOf(id));
        probes.add(placing, pos.x, pos.y);
        setPlacing(null);
        return;
      }
      if (session.compare && id !== session.editing) scenarios.setEditing(id);
    }, { capture: true });
  }
  function renderMarkers(): void {
    for (const id of ['A', 'B'] as const) {
      const p = session.paramsOf(id);
      renderSliceMarkers(wraps[id], probes.list, p.domainW, p.domainH);
    }
    renderProbeChips($('probe-list'), probes, 2);
  }
  probes.onChange = () => {
    for (const id of session.active()) session.scenarios[id].log.setProbes(probes.list);
    // Show the new probe's headline quantity.
    const last = probes.list[probes.list.length - 1];
    if (last) probeQuantity.value = primaryQuantity(last);
    renderMarkers();
    refresh();
  };

  bindInstrumentSettings(settings, refresh);

  // Seed
  function syncSeed(): void {
    const el = $input('seed');
    if (document.activeElement !== el) el.value = String(params.seed);
  }
  const reseed = (seed: number) => {
    params.seed = seed;
    syncSeed();
    scenarios.resetSim();
    notifyShare();
  };
  $input('seed').addEventListener('change', () => reseed(sanitizeSeed(Number($input('seed').value))));
  $button('seed-new').addEventListener('click', () => reseed(randomSeed()));

  // Weather
  setupWeatherImport(
    { input: 'weather-place', button: 'weather-import', status: 'weather-status', windButton: 'weather-wind' },
    (tAmb, rhAmb) => {
      params.tAmb = tAmb;
      params.rhAmb = rhAmb;
      syncControlsUI(params);
      notifyShare();
    },
    (windSpeed, windFromDeg) => {
      params.windSpeed = windSpeed;
      params.windFromDeg = windFromDeg;
      syncControlsUI(params);
      notifyShare();
    },
  );

  return {
    refresh,
    renderMarkers,
    syncSeed,
    chart(name) {
      refresh();
      const c = charts[name];
      return { labels: c.labels, data: c.data.map((col) => Array.from(col, (v) => (v === undefined ? null : v))) };
    },
    setProbeQuantity(q) {
      probeQuantity.value = q;
      refresh();
    },
  };
}
