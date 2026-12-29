import { cellSize, type Params } from './sim/params';
import { SOLID_WET_SLOTS } from './sim/fields';
import { N_SOLID_FACES, solidCount } from './sim/solids';
import { SIM_PARAMS_LAYOUT, packSimParams } from './sim/simParamsUniform';
import { UniformWriter } from './sim/uniformWriter';
import { readSoil, runSoilKernel, type SoilKernelCase, type SoilKernelResult, type SoilReadout } from './solver/soilKernel';
import { SLICE_VARIANT } from './solver/variant';
import { DROPLET_STRIDE } from './sim/droplets';
import { applyPreset, getPreset, SIM_PRESETS } from './sim/presets';
import type { ApplyStateResult } from './sim/state';
import { sampleFieldDiagnostics } from './render/fieldDiagnostics';
import { windVector } from './physics/wind';
import { sliceOverlayField } from './scale/fields';
import type { ScaleStore } from './scale/store';
import { readBufferOnce } from './gpu/readback';
import type { GpuApp, TierInfo } from './gpu/app';
import type { ScenarioId, SliceGpu } from './slice/gpu';
import type { ProbeDef, ProbeReading, RawRecord } from './instruments/layout';
import type { ProbeQuantity } from './instruments/log';

/** The measure-and-compare tool, for scripts/tool-acceptance.mjs. */
export interface SliceToolHarness {
  /** Replace the probes (ids p1, p2, … are assigned). */
  setProbes: (defs: Omit<ProbeDef, 'id'>[]) => void;
  /** Resolve once every instrument sample in flight was delivered (then the charts refresh). */
  drain: () => Promise<void>;
  /** The CSV export of a scenario's series. */
  csv: (id?: ScenarioId) => string;
  columns: (id?: ScenarioId) => string[];
  /** What a chart draws now: its line labels and `[x, ...lines]` (alignment gaps as null). */
  chart: (name: 'front' | 'speed' | 'probes' | 'budget') => { labels: string[]; data: (number | null)[][] };
  setProbeQuantity: (q: ProbeQuantity) => void;
  compare: (on: boolean) => Promise<void>;
  edit: (id: ScenarioId) => void;
  /** The replay link of a scenario's current run. */
  replayLink: (id?: ScenarioId) => string | null;
  /** The last GPU record delivered. */
  latestRaw: (id?: ScenarioId) => RawRecord | null;
  /** The CPU twin (src/instruments/cpu.ts) on the current fields. */
  cpuRecord: (id?: ScenarioId) => Promise<Omit<RawRecord, 'evapRaw'>>;
  /** Scenario B's last frame (PNG data URL). */
  snapshotB: () => Promise<string>;
  /** Recorded changes still to replay (null: not replaying). */
  replayRemaining: () => number | null;
  /** Trigger a burst on the edited scenario, as the Burst button does. */
  burst: () => void;
}

/**
 * `?harness` API of the slice (`window.__wmSlice`), the counterpart of the
 * yard volume's `window.__wmVolume`. The page renders offscreen and never
 * starts a frame loop: frames advance only through `run`. Used by
 * scripts/parity.mjs (captures and device-loss checks).
 */
export interface SliceHarnessApi {
  params: Params;
  presets: () => string[];
  applyPreset: (id: string) => Promise<void>;
  set: (patch: Partial<Params>) => Promise<void>;
  reset: () => Promise<void>;
  /**
   * Advance `frames` simulation frames, then wait for the GPU. One is drawn
   * per simulation frame, or per `perDraw` (default 1): the result is the same.
   */
  run: (frames: number, perDraw?: number) => Promise<void>;
  /** Raw readback of the current fields. */
  dump: () => Promise<Record<string, number[]>>;
  /** The solid mask, one word per cell (0 fluid); not part of `dump`. */
  mask: () => Promise<number[]>;
  /**
   * Live drops and their sizes: count, mean radius, Sauter radius r32 =
   * Σr³/Σr² (m), and per radius bin (edges in µm) the count and mean
   * position (m). For checking the drop-size distributions, size sorting and
   * coalescence; not part of `dump`, so parity captures are unchanged.
   */
  dropStats: (edgesUm?: number[]) => Promise<{
    live: number; meanR: number; r32: number; edgesUm: number[]; counts: number[]; meanX: number[]; meanY: number[];
  }>;
  /**
   * The skin and soil column of every ground column, and its wetness
   * (docs/physics.md "Soil column"). Not part of `dump`, so parity captures are unchanged.
   */
  soil: () => Promise<SoilReadout>;
  /**
   * Run the `soil_column` kernel once on synthetic columns at the current
   * grid, dt and T_amb (src/solver/soilKernel.ts), with the values the CPU
   * twin needs to repeat the step (f32 as the GPU sees them).
   */
  soilKernel: (cases: SoilKernelCase[]) => Promise<{ results: SoilKernelResult[]; dt: number; tAmb: number; dz: number }>;
  diagnostics: () => Promise<{
    minT: number; maxT: number; maxSpeed: number; maxDivergence: number; emitted: number; finite: boolean;
  }>;
  snapshot: () => Promise<string>;
  adapter: () => string;
  /** The hover readout's sample at (x, y) m (src/instruments/readout.ts). */
  readAt: (x: number, y: number, id?: ScenarioId) => Promise<ProbeReading>;
  /** Step one frame and return the automatic limits of the shown overlay (display units). */
  autoRange: () => Promise<{ lo: number; hi: number }>;
  tool: SliceToolHarness;
  /** Destroy the device as a driver reset would; resolves once the app has rebuilt. */
  loseDevice: () => Promise<void>;
  /** GpuApp state and device generation (1 after start, +1 per recovery). */
  status: () => { state: string; generation: number };
  /** The quality tier and how it was chosen (src/gpu/tiers.ts). */
  tier: () => TierInfo | null;
}

declare global {
  interface Window { __wmSlice?: SliceHarnessApi; __wmSliceError?: string }
}

interface SliceHooks {
  applySimulationChanges: (result?: ApplyStateResult) => void;
  resetSim: () => void;
  scales: ScaleStore;
  tool: SliceToolHarness;
}

export function installSliceHarness(app: GpuApp<SliceGpu>, params: Params, hooks: SliceHooks): void {
  const gpu = (): SliceGpu => {
    if (!app.resources) throw new Error(`slice harness: no GPU resources (state ${app.state})`);
    return app.resources;
  };
  /** Scenario A (what `set`, `dump` and the parity captures use) and the device. */
  const res = () => ({ ...gpu().a, device: gpu().device });
  const settle = () => res().device.queue.onSubmittedWorkDone();
  const read = async (src: GPUBuffer, bytes: number, kind: 'f32' | 'u32' = 'f32'): Promise<number[]> => {
    const data = await readBufferOnce(res().device, src, bytes);
    return Array.from(kind === 'u32' ? new Uint32Array(data) : new Float32Array(data));
  };

  const api: SliceHarnessApi = {
    params,
    presets: () => SIM_PRESETS.map((pr) => pr.id),
    async applyPreset(id) {
      const preset = getPreset(id);
      if (!preset) throw new Error(`unknown preset ${id}`);
      applyPreset(params, preset);
      hooks.applySimulationChanges();
      await settle();
    },
    async set(patch) {
      const prev = { nx: params.nx, ny: params.ny, solid: params.solidObstacles };
      Object.assign(params, patch);
      if (params.nx !== prev.nx || params.ny !== prev.ny) {
        hooks.applySimulationChanges({ needsGridRebuild: true, warnings: [], adjusted: [] });
      } else if (params.solidObstacles !== prev.solid) {
        const r = res();
        r.sim.getFields().writeSolids(r.device.queue, params);
      }
      await settle();
    },
    async reset() {
      hooks.resetSim();
      await settle();
    },
    run: (frames, perDraw) => app.run(frames, 1 / 60, perDraw),
    async dump() {
      const r = res();
      const f = r.sim.getFields();
      const n = f.n;
      return {
        vel: await read(f.vel0, n * 8),
        T: await read(f.T0, n * 4),
        q: await read(f.q0, n * 4),
        p: await read(f.p0, n * 4),
        // The slots in use: ground columns, then two faces per object of the scene.
        wet: await read(f.wet, (params.nx + solidCount(params) * N_SOLID_FACES) * 4),
        qDep: await read(f.qDep, params.nx * 4),
        emitted: await read(r.drops.counter, 4, 'u32'),
      };
    },
    async mask() {
      const f = res().sim.getFields();
      return read(f.solid, f.n * 4, 'u32');
    },
    async dropStats(edgesUm = [50, 100, 200, 400, 800]) {
      const r = res();
      const words = DROPLET_STRIDE / 4;
      const raw = await read(r.drops.pool, r.drops.max * DROPLET_STRIDE);
      const alive = new Uint32Array(new Float32Array(raw).buffer);
      let live = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      const counts = new Array<number>(edgesUm.length + 1).fill(0);
      const sx = new Array<number>(edgesUm.length + 1).fill(0);
      const sy = new Array<number>(edgesUm.length + 1).fill(0);
      for (let i = 0; i < r.drops.max; i++) {
        if (alive[i * words + 5] === 0) continue;
        const rad = raw[i * words + 4] ?? 0;
        live++;
        s1 += rad;
        s2 += rad * rad;
        s3 += rad * rad * rad;
        const um = rad * 1e6;
        let b = 0;
        while (b < edgesUm.length && um >= (edgesUm[b] ?? Infinity)) b++;
        counts[b] = (counts[b] ?? 0) + 1;
        sx[b] = (sx[b] ?? 0) + (raw[i * words] ?? 0);
        sy[b] = (sy[b] ?? 0) + (raw[i * words + 1] ?? 0);
      }
      const mean = (v: number[]) => v.map((x, b) => ((counts[b] ?? 0) > 0 ? x / (counts[b] ?? 1) : 0));
      return { live, meanR: live ? s1 / live : 0, r32: s2 > 0 ? s3 / s2 : 0, edgesUm, counts, meanX: mean(sx), meanY: mean(sy) };
    },
    async soil() {
      const f = res().sim.getFields();
      return readSoil(res().device, f.wet, f.surfaceSlots, f.n, f.floorSlots, f.cellData.sw);
    },
    async soilKernel(cases) {
      const w = new UniformWriter(SIM_PARAMS_LAYOUT.BYTE_LENGTH);
      packSimParams(w, 0, params, 0, 0, 0);
      const results = await runSoilKernel(res().device, SLICE_VARIANT, w.buffer, {
        n: [params.nx, params.ny], surfaceSlots: params.nx + SOLID_WET_SLOTS, velStride: 8,
      }, cases);
      return { results, dt: Math.fround(params.dt), tAmb: Math.fround(params.tAmb), dz: Math.fround(cellSize(params)) };
    },
    async diagnostics() {
      const r = res();
      const s = await sampleFieldDiagnostics(
        r.device, r.diagnostics, r.sim.getFields(), r.drops, windVector(params).x,
      );
      return {
        minT: s.minTemperature, maxT: s.maxTemperature, maxSpeed: Math.sqrt(s.maxSpeedSquared),
        maxDivergence: s.maxDivergence, emitted: s.emitted, finite: !s.hasNaN,
      };
    },
    snapshot: () => app.snapshot(),
    readAt(x, y, id = 'A') {
      const g = id === 'A' ? gpu().a : gpu().b;
      if (!g) throw new Error('scenario B is not running');
      return g.readout.read(g.sim.getFields(), { x, y, z: 0 });
    },
    autoRange() {
      const field = sliceOverlayField(params.overlay);
      if (!field) throw new Error(`overlay ${params.overlay} has no colour range`);
      return hooks.scales.measureAuto(field, () => app.run(1, 1 / 60));
    },
    tool: hooks.tool,
    adapter: () => {
      const info = app.gpu?.adapter.info;
      return `${info?.vendor ?? ''} ${info?.description ?? ''}`.trim();
    },
    async loseDevice() {
      await app.loseDevice();
    },
    status: () => ({ state: app.state, generation: app.generation }),
    tier: () => app.tierInfo,
  };

  // Publish once the first device is ready (scripts wait for `__wmSlice`);
  // a start that fails publishes `__wmSliceError` instead.
  void app.whenGeneration(1).then(() => { window.__wmSlice = api; });
}
