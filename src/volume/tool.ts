import { CountInterval } from '../gpu/frameClock';
import { createInstruments, type Instruments } from '../instruments/gpu';
import { DEFAULT_INSTRUMENT_SETTINGS, type InstrumentSettings, type ProbeKind, type RawRecord, isProbeKind } from '../instruments/layout';
import { deriveDiagnostics } from '../instruments/derive';
import { InstrumentLog, PROBE_QUANTITIES, primaryQuantity, probeKey, probeQuantities, isProbeQuantity } from '../instruments/log';
import { instrumentsCpu } from '../instruments/cpu';
import { ambientHumidity } from '../physics/params';
import { windVector } from '../physics/wind';
import { randomSeed, sanitizeSeed } from '../sim/seed';
import { VOLUME_VARIANT } from '../solver/variant';
import { LiveChart, PROBE_COLORS, SCENARIO_COLORS, type ChartData, type LineSpec } from '../tool/charts';
import { downloadText, exportName } from '../tool/capture';
import { renderDiagnosticTable } from '../tool/diagTable';
import { setupExportPanel } from '../tool/exportPanel';
import type { LegendModel } from '../scale/legend';
import { readFieldDump, type SimDump } from '../tool/fieldDump';
import { bindInstrumentSettings } from '../tool/instrumentSettings';
import { ProbeSet, renderProbeChips } from '../tool/probesUi';
import { setupWeatherImport } from '../tool/weatherUi';
import { spacing } from './grid';
import type { VolumeFields } from './fields';
import type { VolumeParams } from './params';
import type { VolumeSim } from './step';
import { emitterWorldY } from './terrain';
import { $, $input, $select, $table } from '../ui/dom';

/**
 * The yard volume's measure panel: probes placed by coordinates, the
 * cold-pool diagnostics in all four ground directions against the
 * density-current estimate, live charts, CSV / PNG / WebM / VTK export and
 * the run seed. The GPU side (one {@link Instruments} per device) is owned by
 * the app's `VolumeGpu`; this module records, collects and draws.
 */

export interface VolumeToolGpu {
  device: GPUDevice;
  fields: VolumeFields;
  sim: VolumeSim;
  instruments: Instruments;
}

/** The volume's instruments harness (`window.__wmVolume.tool`). */
export interface VolumeToolHarness {
  setProbes: (defs: { kind: ProbeKind; x: number; y: number; z: number }[]) => void;
  drain: () => Promise<void>;
  csv: () => string;
  latestRaw: () => RawRecord | null;
  cpuRecord: () => Promise<Omit<RawRecord, 'evapRaw'>>;
}

export function createVolumeInstruments(device: GPUDevice): Promise<Instruments> {
  return createInstruments(device, VOLUME_VARIANT, 'volume');
}

export interface VolumeTool {
  /** After a device build: route samples into the log. */
  bind: (r: VolumeToolGpu) => void;
  /** With the sim reset. */
  reset: (r: VolumeToolGpu | null) => void;
  /** After the frame's substeps, in the same encoder. */
  record: (r: VolumeToolGpu, enc: GPUCommandEncoder) => void;
  afterSubmit: (r: VolumeToolGpu) => void;
  /** After each displayed frame: refresh the charts when enough new samples are in. */
  afterFrame: () => void;
  /** A video is being recorded. */
  recording: () => boolean;
  harness: VolumeToolHarness;
}

/** What the panel needs of the app: its current GPU set (null without a device). */
export interface VolumeToolApp {
  readonly resources: VolumeToolGpu | null;
}

export function setupVolumeTool(
  app: VolumeToolApp,
  canvas: HTMLCanvasElement,
  params: VolumeParams,
  hooks: {
    reset: () => void;
    onAmbient: () => void;
    /** The legends on screen, for PNG / WebM exports. */
    legends: () => LegendModel[];
  },
): VolumeTool {
  const settings: InstrumentSettings = { ...DEFAULT_INSTRUMENT_SETTINGS };
  const log = new InstrumentLog(3, () => settings.froudeK);
  const probes = new ProbeSet();
  let lastRaw: RawRecord | null = null;
  /** Charts and table refresh every this many samples; at each one while paused (single steps). */
  const refreshDue = new CountInterval(6);

  const charts = {
    front: new LiveChart($('chart-front'), 'Cold-pool edge — and gust front, dashed — furthest from the hose', 'm'),
    speed: new LiveChart($('chart-speed'), 'Front speed — and k√(g′h), dashed', 'm/s'),
    probes: new LiveChart($('chart-probes'), 'Probes', ''),
    budget: new LiveChart($('chart-budget'), 'Water evaporated — and vapour excess, dashed', 'g'),
  };
  const quantity = $select('probe-quantity');
  for (const q of probeQuantities(3)) {
    const m = PROBE_QUANTITIES[q];
    quantity.add(new Option(`Probes: ${m.label} (${m.unit})`, q));
  }
  quantity.addEventListener('change', () => refresh());

  const color = SCENARIO_COLORS.A;
  function refresh(): void {
    const st = log.store;
    const pair = (chart: LiveChart, solid: string, dashed: string, a: string, b: string) => {
      const lines: LineSpec[] = [{ label: a, color }, { label: b, color, dash: true }];
      chart.update(lines, [st.time, st.data(solid)!, st.data(dashed)!]);
    };
    pair(charts.front, 'cold_front_m', 'gust_front_m', 'cold-pool edge', 'gust front');
    pair(charts.speed, 'front_speed_m_s', 'theory_speed_m_s', 'measured', 'k√(g′h)');
    pair(charts.budget, 'evaporated_g', 'vapor_excess_g', 'evaporated', 'vapour excess');
    const q = quantity.value;
    if (!isProbeQuantity(q)) return;
    const shown = probes.list.slice(0, PROBE_COLORS.length);
    const data: ChartData = [st.time, ...shown.map((p) => st.data(probeKey(p, q)) ?? [])];
    charts.probes.update(shown.map((p, i) => ({ label: p.id.toUpperCase(), color: PROBE_COLORS[i]! })), data, PROBE_QUANTITIES[q].unit);
    renderDiagnosticTable($table('diag-table'), 3, [{ name: 'Run', color, log, froudeK: settings.froudeK }]);
    const dropped = app.resources?.instruments.dropped ?? 0;
    $('inst-status').textContent = `${st.length.toLocaleString()} samples` +
      (dropped ? ` · ${dropped} frames not sampled (readback busy)` : '') + ' · hover a row for its definition';
  }

  // Probes
  const renderProbes = () => renderProbeChips($('probe-list'), probes, 3);
  probes.onChange = () => {
    log.setProbes(probes.list);
    const last = probes.list[probes.list.length - 1];
    if (last) quantity.value = primaryQuantity(last);
    renderProbes();
    refresh();
  };
  $('probe-add').addEventListener('click', () => {
    const num = (id: string) => Number($input(id).value);
    const [x, y, z] = [num('probe-x'), num('probe-y'), num('probe-z')];
    if (![x, y, z].every(Number.isFinite)) return;
    const kind = $select('probe-kind').value;
    if (isProbeKind(kind)) probes.add(kind, x, y, z);
  });
  $('probe-clear').addEventListener('click', () => probes.clear());

  bindInstrumentSettings(settings, refresh);

  // Seed
  const seedEl = $input('seed');
  const syncSeed = () => { if (document.activeElement !== seedEl) seedEl.value = String(params.seed); };
  seedEl.addEventListener('change', () => {
    params.seed = sanitizeSeed(Number(seedEl.value));
    syncSeed();
    hooks.reset();
  });
  $('seed-new').addEventListener('click', () => {
    params.seed = randomSeed();
    syncSeed();
    hooks.reset();
  });
  syncSeed();

  // Weather
  setupWeatherImport(
    { input: 'weather-place', button: 'weather-import', status: 'weather-status', windButton: 'weather-wind' },
    (tAmb, rhAmb) => {
      params.tAmb = tAmb;
      params.rhAmb = rhAmb;
      hooks.onAmbient();
    },
    (windSpeed, windFromDeg) => {
      params.windSpeed = windSpeed;
      params.windFromDeg = windFromDeg;
      hooks.onAmbient();
    },
  );

  // Exports
  const simTime = () => app.resources?.sim.time ?? 0;
  const exports = setupExportPanel({
    panels: () => [{ source: canvas }],
    footer: () => `wind_manager yard · t = ${simTime().toFixed(2)} s · seed ${params.seed}`,
    time: simTime,
    name: () => 'yard',
    legends: hooks.legends,
    csv: () => {
      downloadText(log.store.toCsv(), exportName('yard-probes', simTime(), 'csv'));
      return `CSV: ${log.store.length} rows.`;
    },
    vtk: async () => ({ dump: await readDump(), title: 'wind_manager yard volume', name: 'yard-fields' }),
  });

  async function readDump(): Promise<SimDump> {
    const r = app.resources;
    if (!r) throw new Error('No GPU fields yet.');
    const f = r.fields;
    const g = f.grid;
    return readFieldDump(r.device, f, f.pressure[0]!.p0, 3, () => ({
      n: [g.nx, g.ny, g.nz],
      h: spacing(g),
      tAmb: params.tAmb,
      qAmb: ambientHumidity(params),
      time: r.sim.time,
    }));
  }

  const source = (): [number, number, number] | null => {
    const em = params.emitters.find((e) => e.type === 'water');
    const ground = app.resources?.fields.ground;
    return em ? [em.x, ground ? emitterWorldY(ground, em) : em.y, em.z] : null;
  };

  renderProbes();
  refresh();

  return {
    bind(r) {
      r.instruments.onSample = (s) => {
        const [hx, hy, hz] = spacing(r.fields.grid);
        lastRaw = s.raw;
        log.add(s.time, s.frame, deriveDiagnostics(s.raw, {
          dim: 3, cellVolume: hx * hy * hz, columnArea: hx * hz,
          tAmb: params.tAmb, rhAmb: params.rhAmb, froudeK: settings.froudeK,
        }));
      };
    },
    reset(r) {
      log.clear();
      log.setProbes(probes.list);
      lastRaw = null;
      if (r) r.instruments.reset(r.device.queue);
      syncSeed();
      refresh();
    },
    record(r, enc) {
      r.instruments.configure(source(), settings, probes.list);
      r.instruments.record(enc, r.fields, { time: r.sim.time, frame: r.sim.frame });
    },
    afterSubmit(r) {
      r.instruments.collect();
      exports.capture();
    },
    afterFrame() {
      if (refreshDue.due(log.store.length, params.paused)) refresh();
    },
    recording: () => exports.recording,
    harness: {
      setProbes: (defs) => probes.set(defs),
      async drain() {
        await app.resources?.instruments.drain();
        refresh();
      },
      csv: () => log.store.toCsv(),
      latestRaw: () => lastRaw,
      async cpuRecord() {
        const d = await readDump();
        return instrumentsCpu(
          { dim: 3, n: d.n, h: d.h, vel: d.vel, T: d.T, q: d.q, mask: d.mask, groundRow: d.groundRow, tAmb: d.tAmb, qAmb: d.qAmb, wind: windVector(params) },
          source(), settings, probes.list,
        );
      },
    },
  };
}
