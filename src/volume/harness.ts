import { readBufferOnce } from '../gpu/readback';
import type { GpuApp } from '../gpu/app';
import { volumeBufferTable, type BufferRow } from './grid';
import type { VolumeParams } from './params';
import { probeVolume, type VolumeProbe } from './probe';
import type { VolumeGpu } from './main';

/**
 * `?harness` API of the yard volume (`window.__wmVolume`): the page renders
 * offscreen and frames advance only through `run`. Used by
 * scripts/volume-acceptance.mjs and scripts/parity.mjs.
 */
export interface VolumeHarnessApi {
  params: VolumeParams;
  bufferTable: () => BufferRow[];
  applyPreset: (id: string) => void;
  set: (patch: Partial<VolumeParams>) => Promise<void>;
  reset: () => void;
  /** Advance `frames` frames (solver + scene update + draw), then wait for the GPU. */
  run: (frames: number) => Promise<void>;
  probe: () => Promise<VolumeProbe>;
  snapshot: () => Promise<string>;
  adapter: () => string;
  /** Raw readback of the current fields, for parity captures and debugging. */
  dump: () => Promise<Record<string, number[]>>;
  /** Destroy the device as a driver reset would; resolves once the app has rebuilt. */
  loseDevice: () => Promise<void>;
  /** GpuApp state and device generation (1 after start, +1 per recovery). */
  status: () => { state: string; generation: number };
}

declare global {
  interface Window { __wmVolume?: VolumeHarnessApi; __wmVolumeError?: string }
}

interface VolumeHooks {
  applyPreset: (id: string) => void;
  reset: () => void;
  rebuildGrid: () => boolean;
  writeSolids: () => void;
}

export function installVolumeHarness(app: GpuApp<VolumeGpu>, params: VolumeParams, hooks: VolumeHooks): void {
  const res = (): VolumeGpu => {
    if (!app.resources) throw new Error(`volume harness: no GPU resources (state ${app.state})`);
    return app.resources;
  };
  const read = async (src: GPUBuffer, bytes: number, u32 = false): Promise<number[]> => {
    const data = await readBufferOnce(res().device, src, bytes);
    return Array.from(u32 ? new Uint32Array(data) : new Float32Array(data));
  };

  const api: VolumeHarnessApi = {
    params,
    bufferTable: () => volumeBufferTable(res().fields.grid, params.maxDroplets),
    applyPreset: hooks.applyPreset,
    async set(patch) {
      const gridChanged = patch.gridId !== undefined && patch.gridId !== params.gridId;
      const solidsChanged = patch.solidObstacles !== undefined && patch.solidObstacles !== params.solidObstacles;
      Object.assign(params, patch);
      if (gridChanged) hooks.rebuildGrid();
      else if (solidsChanged) hooks.writeSolids();
      await res().device.queue.onSubmittedWorkDone();
    },
    reset: hooks.reset,
    // Each frame's scene step is `substeps × dt` (see recordFrame), whatever
    // wall-clock step the app passes.
    run: (frames) => app.run(frames),
    probe: () => {
      const r = res();
      return probeVolume(r.device, r.probe, r.fields, r.renderer.state, params, r.sim.time);
    },
    snapshot: () => app.snapshot(),
    adapter: () => {
      const info = app.gpu?.adapter.info;
      return `${info?.vendor ?? ''} ${info?.architecture ?? ''} ${info?.description ?? ''}`.trim();
    },
    async dump() {
      const { fields } = res();
      const lv = fields.pressure[0]!;
      return {
        vel: await read(fields.vel0, fields.n * 16),
        T: await read(fields.T0, fields.n * 4),
        q: await read(fields.q0, fields.n * 4),
        p: await read(lv.p0, fields.n * 4),
        wet: await read(fields.wet, fields.grid.nx * fields.grid.nz * 4),
        emitted: await read(fields.dropCounter, 4, true),
        rhs: await read(lv.rhs, fields.n * 4),
        solid: await read(fields.solid, fields.n * 4, true),
      };
    },
    async loseDevice() {
      await app.loseDevice();
    },
    status: () => ({ state: app.state, generation: app.generation }),
  };

  // Publish once the first device is ready; a failed start sets `__wmVolumeError`.
  void app.whenGeneration(1).then(() => { window.__wmVolume = api; });
}
