import { readBufferOnce } from '../gpu/readback';
import type { GpuApp } from '../gpu/app';
import { volumeBufferTable, type BufferRow } from './grid';
import type { VolumeParams } from './params';
import { probeVolume, type VolumeProbe } from './probe';
import type { VolumeGpu } from './main';
import type { YardCamera } from './camera';
import { spacing } from './grid';
import { voxelizeCpu } from './voxelize';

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
  /**
   * Draw `frames` frames without advancing the solver (the mist's temporal
   * accumulation converges on a still scene): what a screenshot needs. With
   * `animate`, the scene still steps (grass springs, tree sway, tracers and
   * dust move through the frozen wind), e.g. to let them settle after runs
   * that drew only the side view.
   */
  render: (frames: number, animate?: boolean) => Promise<void>;
  /** Place the camera: orbit around a target, or first person at (x, z). */
  camera: (pose: CameraPose) => void;
  /**
   * The GPU voxelizer's mask (what the solver uses) against the CPU
   * reference (voxelizeCpu) for the yard's colliders on the current grid.
   */
  maskCheck: () => { cells: number; solid: number; mismatches: number; colliders: string[] };
  probe: () => Promise<VolumeProbe>;
  snapshot: () => Promise<string>;
  adapter: () => string;
  /**
   * The canopy: fluid cells with leaves, their leaf area (m²), and the water
   * the leaves hold (kg; the `wet` buffer's canopy slots) in how many cells,
   * and the mean wind speed through the leaves.
   */
  canopy: () => Promise<{
    ladCells: number; leafAreaM2: number; waterKg: number; wetCells: number; meanSpeed: number;
    /** Bounds (m) of the leafy cells: [min, max] corners, x y z. */
    ladBox: [number[], number[]] | null;
  }>;
  /** Raw readback of the current fields, for parity captures and debugging. */
  dump: () => Promise<Record<string, number[]>>;
  /** Destroy the device as a driver reset would; resolves once the app has rebuilt. */
  loseDevice: () => Promise<void>;
  /** GpuApp state and device generation (1 after start, +1 per recovery). */
  status: () => { state: string; generation: number };
}

export type CameraPose =
  | { mode: 'orbit'; target: [number, number, number]; yaw: number; pitch: number; dist: number }
  | { mode: 'walk'; x: number; z: number; yaw: number; pitch: number };

declare global {
  interface Window { __wmVolume?: VolumeHarnessApi; __wmVolumeError?: string }
}

interface VolumeHooks {
  applyPreset: (id: string) => void;
  reset: () => void;
  rebuildGrid: () => boolean;
  applySolids: () => Promise<void>;
  solidsPending: () => Promise<void> | null;
  /** While on, a paused frame still steps the scene (not the solver). */
  animateScene: (on: boolean) => void;
}

export function installVolumeHarness(app: GpuApp<VolumeGpu>, params: VolumeParams, camera: YardCamera, hooks: VolumeHooks): void {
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
      else if (solidsChanged) await hooks.applySolids();
      await hooks.solidsPending();
      await res().device.queue.onSubmittedWorkDone();
    },
    reset: hooks.reset,
    // Each frame's scene step is `substeps × dt` (see recordFrame), whatever
    // wall-clock step the app passes. The solver waits for a pending voxelization.
    async run(frames) {
      await hooks.solidsPending();
      await app.run(frames);
    },
    async render(frames, animate = false) {
      const paused = params.paused;
      params.paused = true;
      hooks.animateScene(animate);
      try {
        await app.run(frames);
      } finally {
        params.paused = paused;
        hooks.animateScene(false);
      }
    },
    camera(pose) {
      camera.mode = pose.mode;
      params.cameraMode = pose.mode;
      if (pose.mode === 'orbit') {
        camera.target = [...pose.target];
        camera.yaw = pose.yaw;
        camera.pitch = pose.pitch;
        camera.dist = pose.dist;
      } else {
        camera.walkPos = [pose.x, camera.walkPos[1], pose.z];
        camera.walkYaw = pose.yaw;
        camera.walkPitch = pose.pitch;
        camera.walkVel = [0, 0];
      }
    },
    maskCheck() {
      const { fields, yard } = res();
      const g = fields.grid;
      const cpu = params.solidObstacles ? voxelizeCpu(yard.colliders, g, spacing(g)) : new Uint32Array(fields.n);
      let mismatches = 0;
      let solid = 0;
      for (let i = 0; i < fields.n; i++) {
        if (cpu[i] !== fields.mask[i]) mismatches++;
        if (fields.mask[i]) solid++;
      }
      return { cells: fields.n, solid, mismatches, colliders: yard.colliders.map((c) => c.name) };
    },
    probe: () => {
      const r = res();
      return probeVolume(r.device, r.probe, r.fields, r.renderer.state, params, r.sim.time);
    },
    snapshot: () => app.snapshot(),
    adapter: () => {
      const info = app.gpu?.adapter.info;
      return `${info?.vendor ?? ''} ${info?.architecture ?? ''} ${info?.description ?? ''}`.trim();
    },
    async canopy() {
      const { fields } = res();
      const g = fields.grid;
      const cellVol = spacing(g).reduce((a, b) => a * b, 1);
      const floor = g.nx * g.nz;
      const water = (await read(fields.wet, (floor + fields.n) * 4)).slice(floor);
      const vel = await read(fields.vel0, fields.n * 16);
      let speed = 0;
      const h = spacing(g);
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      let ladCells = 0, leafAreaM2 = 0, waterKg = 0, wetCells = 0;
      fields.cellData.lad.forEach((lad, k) => {
        if (lad > 0) {
          ladCells++;
          leafAreaM2 += lad * cellVol;
          speed += Math.hypot(vel[4 * k]!, vel[4 * k + 1]!, vel[4 * k + 2]!);
          const ijk = [k % g.nx, Math.floor(k / g.nx) % g.ny, Math.floor(k / (g.nx * g.ny))];
          ijk.forEach((c, a) => { lo[a] = Math.min(lo[a]!, c * h[a]!); hi[a] = Math.max(hi[a]!, (c + 1) * h[a]!); });
        }
        const w = water[k]!;
        if (w > 0) { wetCells++; waterKg += w * cellVol; }
      });
      return { ladCells, leafAreaM2, waterKg, wetCells, meanSpeed: ladCells ? speed / ladCells : 0, ladBox: ladCells ? [lo, hi] : null };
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
