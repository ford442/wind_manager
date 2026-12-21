import { readBufferOnce } from '../gpu/readback';
import type { GpuApp, TierInfo } from '../gpu/app';
import { volumeBufferTable, type BufferRow } from './grid';
import { volumeGrid, volumeSpacing, type VolumeParams } from './params';
import { packVolParams, VOL_PARAMS_LAYOUT } from './uniforms';
import { UniformWriter } from '../sim/uniformWriter';
import { readSoil, runSoilKernel, type SoilKernelCase, type SoilKernelResult, type SoilReadout } from '../solver/soilKernel';
import { VOLUME_VARIANT } from '../solver/variant';
import { VOL_BYTES } from './grid';
import { probeVolume, type VolumeProbe } from './probe';
import type { VolumeGpu } from './main';
import type { YardCamera } from './camera';
import { spacing } from './grid';
import { voxelizeCpu } from './voxelize';
import type { VolumeToolHarness } from './tool';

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
  /** Raw readback of the current fields, for parity captures and debugging. */
  dump: () => Promise<Record<string, number[]>>;
  /** The skin and soil column of every floor cell, and its wetness (README "Soil column"); not part of `dump`. */
  soil: () => Promise<SoilReadout>;
  /**
   * Run the `soil_column` kernel once on synthetic columns at the current
   * grid, dt and T_amb (src/solver/soilKernel.ts), with the values the CPU
   * twin needs to repeat the step (f32 as the GPU sees them).
   */
  soilKernel: (cases: SoilKernelCase[]) => Promise<{ results: SoilKernelResult[]; dt: number; tAmb: number; dz: number }>;
  /** Destroy the device as a driver reset would; resolves once the app has rebuilt. */
  loseDevice: () => Promise<void>;
  /** GpuApp state and device generation (1 after start, +1 per recovery). */
  status: () => { state: string; generation: number };
  /** The quality tier and how it was chosen (src/gpu/tiers.ts). */
  tier: () => TierInfo | null;
  /** Probes and diagnostics (src/volume/tool.ts). */
  tool: VolumeToolHarness;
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
  tool: VolumeToolHarness;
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
    async soil() {
      const { fields, device } = res();
      return readSoil(device, fields.wet, fields.surfaceSlots, fields.n, fields.floorSlots, fields.cellData.sw);
    },
    async soilKernel(cases) {
      const w = new UniformWriter(VOL_PARAMS_LAYOUT.BYTE_LENGTH);
      packVolParams(w, 0, params, 0, 0, 0);
      const g = volumeGrid(params);
      const results = await runSoilKernel(res().device, VOLUME_VARIANT, w.buffer, {
        n: [g.nx, g.ny, g.nz], surfaceSlots: g.nx * g.nz, velStride: VOL_BYTES.vel,
      }, cases);
      return {
        results, dt: Math.fround(params.dt), tAmb: Math.fround(params.tAmb), dz: Math.fround(volumeSpacing(params)[1]),
      };
    },
    async loseDevice() {
      await app.loseDevice();
    },
    status: () => ({ state: app.state, generation: app.generation }),
    tier: () => app.tierInfo,
    tool: hooks.tool,
  };

  // Publish once the first device is ready; a failed start sets `__wmVolumeError`.
  void app.whenGeneration(1).then(() => { window.__wmVolume = api; });
}
