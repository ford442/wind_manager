import { CountInterval } from '../gpu/frameClock';
import { readBufferOnce } from '../gpu/readback';
import { createInstruments, type Instruments } from '../instruments/gpu';
import { DEFAULT_INSTRUMENT_SETTINGS, type InstrumentSettings, type ProbeKind, type RawRecord, isProbeKind } from '../instruments/layout';
import { deriveDiagnostics } from '../instruments/derive';
import { InstrumentLog, PROBE_QUANTITIES, primaryQuantity, probeKey, probeQuantities, isProbeQuantity } from '../instruments/log';
import { instrumentsCpu } from '../instruments/cpu';
import { fieldsToVtk, type FieldDump } from '../analysis/vtk';
import { ambientHumidity } from '../physics/params';
import { windVector } from '../physics/wind';
import { randomSeed, sanitizeSeed } from '../sim/seed';
import { VOLUME_VARIANT } from '../solver/variant';
import { LiveChart, PROBE_COLORS, SCENARIO_COLORS, type ChartData, type LineSpec } from '../tool/charts';
import { CanvasRecorder, composite, downloadBlob, downloadText, exportName } from '../tool/capture';
import { renderDiagnosticTable } from '../tool/diagTable';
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
  hooks: { reset: () => void; onAmbient: () => void },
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

  // Settings
  const bindSetting = (id: string, key: keyof InstrumentSettings) => {
    const el = $input(id);
    el.value = String(settings[key]);
    el.addEventListener('change', () => {
      const v = Number(el.value);
      if (Number.isFinite(v) && v > 0) settings[key] = v;
      el.value = String(settings[key]);
      refresh();
    });
  };
  bindSetting('inst-dtv', 'coldDtv');
  bindSetting('inst-layer', 'layerH');
  bindSetting('inst-gust', 'frontSpeed');
  bindSetting('inst-k', 'froudeK');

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
  const compositeCanvas = document.createElement('canvas');
  const video = new CanvasRecorder();
  let pendingPng = false;
  const status = (msg: string, bad = false) => {
    const el = $('export-status');
    el.textContent = msg;
    el.classList.toggle('bad', bad);
  };
  const simTime = () => app.resources?.sim.time ?? 0;
  $('export-csv').addEventListener('click', () => {
    downloadText(log.store.toCsv(), exportName('yard-probes', simTime(), 'csv'));
    status(`CSV: ${log.store.length} rows.`);
  });
  $('export-png').addEventListener('click', () => {
    pendingPng = true;
    status('Capturing the next frame…');
  });
  $('export-webm').addEventListener('click', async () => {
    const btn = $('export-webm');
    if (video.recording) {
      const blob = await video.stop();
      btn.textContent = '● Record WebM';
      downloadBlob(blob, exportName('yard', simTime(), 'webm'));
      status(`WebM saved (${(blob.size / 1e6).toFixed(1)} MB).`);
      return;
    }
    try {
      composite(compositeCanvas, [{ source: canvas }]);
      video.start(compositeCanvas);
      btn.textContent = '■ Stop recording';
      status('Recording…');
    } catch (e) {
      status(e instanceof Error ? e.message : String(e), true);
    }
  });
  $('export-vtk').addEventListener('click', async () => {
    try {
      const d = await readDump();
      const bytes = fieldsToVtk(d, 'wind_manager yard volume');
      downloadBlob(new Blob([bytes as BlobPart], { type: 'application/octet-stream' }), exportName('yard-fields', d.time, 'vtk'));
      status(`VTK saved: ${d.n.join('×')} cells, ${(bytes.length / 1e6).toFixed(1)} MB (ParaView: File → Open).`);
    } catch (e) {
      status(e instanceof Error ? e.message : String(e), true);
    }
  });

  async function readDump(): Promise<FieldDump & { groundRow: Uint32Array }> {
    const r = app.resources;
    if (!r) throw new Error('No GPU fields yet.');
    const f = r.fields;
    const n = f.n;
    const read = (b: GPUBuffer, bytes: number) => readBufferOnce(r.device, b, bytes);
    const [vel, T, q, p, solid] = await Promise.all([
      read(f.vel0, n * 16), read(f.T0, n * 4), read(f.q0, n * 4), read(f.pressure[0]!.p0, n * 4), read(f.solid, f.solid.size),
    ]);
    const words = new Uint32Array(solid);
    const g = f.grid;
    return {
      dim: 3,
      n: [g.nx, g.ny, g.nz],
      h: spacing(g),
      vel: new Float32Array(vel),
      T: new Float32Array(T),
      q: new Float32Array(q),
      p: new Float32Array(p),
      mask: words.subarray(0, n),
      groundRow: words.slice(2 * n + f.floorSlots, 2 * n + 2 * f.floorSlots),
      tAmb: params.tAmb,
      qAmb: ambientHumidity(params),
      time: r.sim.time,
    };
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
      if (!pendingPng && !video.recording) return;
      const footer = `wind_manager yard · t = ${r.sim.time.toFixed(2)} s · seed ${params.seed}`;
      composite(compositeCanvas, [{ source: canvas }], footer);
      if (pendingPng) {
        pendingPng = false;
        const t = r.sim.time;
        compositeCanvas.toBlob((blob) => {
          if (blob) downloadBlob(blob, exportName('yard', t, 'png'));
          status(blob ? 'PNG saved.' : 'PNG capture failed.', !blob);
        }, 'image/png');
      }
    },
    afterFrame() {
      if (refreshDue.due(log.store.length, params.paused)) refresh();
    },
    recording: () => video.recording,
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
