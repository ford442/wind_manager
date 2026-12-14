import type { Params } from './sim/params';
import { SOLID_WET_SLOTS } from './sim/fields';
import { DROPLET_STRIDE } from './sim/droplets';
import { applyPreset, getPreset, SIM_PRESETS } from './sim/presets';
import type { ApplyStateResult } from './sim/state';
import { sampleFieldDiagnostics } from './render/fieldDiagnostics';
import { readBufferOnce } from './gpu/readback';
import type { GpuApp } from './gpu/app';
import type { SliceGpu } from './main';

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
  /** Advance `frames` frames (fixed 1/60 s wall clock each), then wait for the GPU. */
  run: (frames: number) => Promise<void>;
  /** Raw readback of the current fields. */
  dump: () => Promise<Record<string, number[]>>;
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
   * The canopy: fluid cells with leaves, their leaf area (m² per metre of
   * depth), the water the leaves hold (kg per metre; the `wet` buffer's canopy
   * slots) in how many cells, the mean wind speed and air temperature in the leafy
   * cells, and the mean air temperature in the cells whose leaves are wet.
   */
  canopy: () => Promise<{
    ladCells: number; leafArea: number; water: number; wetCells: number; meanSpeed: number; meanT: number;
    wetT: number;
  }>;
  diagnostics: () => Promise<{
    minT: number; maxT: number; maxSpeed: number; maxDivergence: number; emitted: number; finite: boolean;
  }>;
  snapshot: () => Promise<string>;
  adapter: () => string;
  /** Destroy the device as a driver reset would; resolves once the app has rebuilt. */
  loseDevice: () => Promise<void>;
  /** GpuApp state and device generation (1 after start, +1 per recovery). */
  status: () => { state: string; generation: number };
}

declare global {
  interface Window { __wmSlice?: SliceHarnessApi; __wmSliceError?: string }
}

interface SliceHooks {
  applySimulationChanges: (result?: ApplyStateResult) => void;
  resetSim: () => void;
}

export function installSliceHarness(app: GpuApp<SliceGpu>, params: Params, hooks: SliceHooks): void {
  const res = (): SliceGpu => {
    if (!app.resources) throw new Error(`slice harness: no GPU resources (state ${app.state})`);
    return app.resources;
  };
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
    run: (frames) => app.run(frames, 1 / 60),
    async dump() {
      const r = res();
      const f = r.sim.getFields();
      const n = f.n;
      return {
        vel: await read(f.vel0, n * 8),
        T: await read(f.T0, n * 4),
        q: await read(f.q0, n * 4),
        p: await read(f.p0, n * 4),
        wet: await read(f.wet, (params.nx + SOLID_WET_SLOTS) * 4),
        qDep: await read(f.qDep, params.nx * 4),
        emitted: await read(r.drops.counter, 4, 'u32'),
      };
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
    async canopy() {
      const f = res().sim.getFields();
      const n = f.n;
      const cellArea = f.h * f.h;
      const water = (await read(f.wet, (f.surfaceSlots + n) * 4)).slice(f.surfaceSlots);
      const vel = await read(f.vel0, n * 8);
      const T = await read(f.T0, n * 4);
      let ladCells = 0, leafArea = 0, w = 0, wetCells = 0, speed = 0, tSum = 0, wetTSum = 0;
      f.cellData.lad.forEach((lad, k) => {
        if (lad > 0) {
          ladCells++;
          leafArea += lad * cellArea;
          speed += Math.hypot(vel[2 * k]!, vel[2 * k + 1]!);
          tSum += T[k]!;
        }
        if (water[k]! > 0) { wetCells++; w += water[k]! * cellArea; wetTSum += T[k]!; }
      });
      return {
        ladCells, leafArea, water: w, wetCells,
        meanSpeed: ladCells ? speed / ladCells : 0, meanT: ladCells ? tSum / ladCells : Number.NaN,
        wetT: wetCells ? wetTSum / wetCells : Number.NaN,
      };
    },
    async diagnostics() {
      const r = res();
      const s = await sampleFieldDiagnostics(r.device, r.diagnostics, r.sim.getFields(), r.drops);
      return {
        minT: s.minTemperature, maxT: s.maxTemperature, maxSpeed: Math.sqrt(s.maxSpeedSquared),
        maxDivergence: s.maxDivergence, emitted: s.emitted, finite: !s.hasNaN,
      };
    },
    snapshot: () => app.snapshot(),
    adapter: () => {
      const info = app.gpu?.adapter.info;
      return `${info?.vendor ?? ''} ${info?.description ?? ''}`.trim();
    },
    async loseDevice() {
      await app.loseDevice();
    },
    status: () => ({ state: app.state, generation: app.generation }),
  };

  // Publish once the first device is ready (scripts wait for `__wmSlice`);
  // a start that fails publishes `__wmSliceError` instead.
  void app.whenGeneration(1).then(() => { window.__wmSlice = api; });
}
