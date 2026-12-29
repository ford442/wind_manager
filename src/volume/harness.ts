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
import { probeTree, yardOf, type VolumeGpu } from './main';
import type { YardCamera } from './camera';
import { gridById, spacing } from './grid';
import { createVoxelizer, voxelizeCpu } from './voxelize';
import type { VolumeToolHarness } from './tool';
import type { EditResult } from '../scene/editor';
import type { YardEditor } from './yardEditor';
import type { YardShare } from './share';
import type { ProbeReading } from '../instruments/layout';
import type { ScaleStore } from '../scale/store';
import { NO_INPUT } from './camera';
import { compileShaderModule } from '../gpu/shader';
import { voxelizeModule } from '../shaders/modules';
import type { TerrainKind } from '../sim/terrain';
import {
  VOL_TERRAIN_MASK, groundAt, groundCellRows, isGroundMask, placeYard, volumeGround, voxelizeGroundCpu,
} from './terrain';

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
  /**
   * Advance `frames` simulation frames, then wait for the GPU. The scene is
   * updated and drawn after each, or after every `perDraw` (default 1).
   */
  run: (frames: number, perDraw?: number) => Promise<void>;
  /** The run so far as a replay link (null before there is one). */
  replayLink: () => string | null;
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
   * reference (voxelizeCpu + voxelizeGroundCpu) for the yard placed on the
   * current ground, on the current grid; and the solver's first air row per
   * column (cell data) against the staircase's (`groundCellRows`).
   */
  maskCheck: () => MaskCheck;
  /**
   * Voxelize the yard placed on each ground on each grid with the GPU pass
   * (a scratch mask, the live fields untouched) and compare with the CPU
   * reference cell for cell; also how far each column's top ground cell is
   * from the height table (at most half a cell).
   */
  voxelParity: (cases: readonly VoxelCase[]) => Promise<VoxelParity[]>;
  /**
   * The drawn ground against the height table and the GPU mask: draws the
   * current view, reads its depth back, and at each (x, z) whose ground is
   * visible there (not behind an object) measures the drawn height minus the
   * table's (`groundAt`). Call after `render` with the yard view on screen.
   */
  groundCheck: (points: readonly [number, number][]) => Promise<GroundCheck>;
  /** Walk forward for `seconds` (60 Hz camera steps, no rendering) from the current walk pose. */
  walk: (seconds: number) => { x: number; z: number; eyeAboveGround: number };
  probe: () => Promise<VolumeProbe>;
  snapshot: () => Promise<string>;
  adapter: () => string;
  /** The hover readout's sample at (x, y, z) m (src/instruments/readout.ts). */
  readAt: (x: number, y: number, z: number) => Promise<ProbeReading>;
  /** Step one frame and return the automatic limits of the slice's field (display units). */
  autoRange: () => Promise<{ lo: number; hi: number }>;
  /** Raw readback of the current fields, for parity captures and debugging. */
  dump: () => Promise<Record<string, number[]>>;
  /** The skin and soil column of every floor cell, and its wetness (docs/physics.md "Soil column"); not part of `dump`. */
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
  /** Import a model as if its file (base64) had been dropped on the yard; the reason when it is refused. */
  importModel: (name: string, base64: string) => Promise<EditResult>;
}

export interface MaskCheck {
  cells: number;
  solid: number;
  ground: number;
  mismatches: number;
  colliders: string[];
  columns: number;
  groundRowMismatches: number;
}
export interface VoxelCase { gridId: string; terrain: TerrainKind; rise: number }
export interface VoxelParity extends VoxelCase {
  cells: number;
  solid: number;
  ground: number;
  mismatches: number;
  /** Largest |top of the column's ground cells − its height| (m), and half a cell for comparison. */
  maxStairGap: number;
  halfCell: number;
}
export interface GroundCheck {
  /** Points whose ground was visible, of those asked. */
  visible: number;
  asked: number;
  /** Largest |drawn − table| height (m) over the visible points. */
  maxError: number;
  /** Visible points whose column's ground cells in the live mask end more than half a cell from the drawn surface. */
  maskMismatches: number;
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
  share: Pick<YardShare, 'play' | 'replaying' | 'replayLink'>;
  scales: ScaleStore;
  tool: VolumeToolHarness;
  importFile: YardEditor['importFile'];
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
      const gridChanged = (patch.gridId !== undefined && patch.gridId !== params.gridId)
        || (patch.terrain !== undefined && patch.terrain !== params.terrain)
        || (patch.terrainRise !== undefined && patch.terrainRise !== params.terrainRise);
      const solidsChanged = (patch.solidObstacles !== undefined && patch.solidObstacles !== params.solidObstacles)
        || (patch.scene !== undefined && patch.scene !== params.scene);
      Object.assign(params, patch);
      if (gridChanged) hooks.rebuildGrid();
      else if (solidsChanged) await hooks.applySolids();
      await hooks.solidsPending();
      await res().device.queue.onSubmittedWorkDone();
    },
    reset: hooks.reset,
    // Each frame's scene step is `substeps × dt` (see recordFrame), whatever
    // wall-clock step the app passes. The solver waits for a pending voxelization.
    async run(frames, perDraw = 1) {
      await hooks.solidsPending();
      if (!hooks.share.replaying()) return app.run(frames, 1 / 60, perDraw);
      // Replaying: draw one at a time and count the frames stepped. Recorded
      // changes land between frames, as the user's did, and a new mask is
      // waited for before the next draw.
      const end = res().sim.frame + frames;
      while (res().sim.frame < end) {
        const from = res().sim.frame;
        hooks.share.play(from);
        await hooks.solidsPending();
        await app.run(Math.min(perDraw, end - from), 1 / 60, perDraw);
        if (res().sim.frame === from && !hooks.solidsPending()) return; // paused
      }
    },
    replayLink: () => hooks.share.replayLink()?.url ?? null,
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
        camera.standOnGround();
        camera.walkYaw = pose.yaw;
        camera.walkPitch = pose.pitch;
        camera.walkVel = [0, 0];
      }
    },
    maskCheck() {
      const { fields, placed } = res();
      const g = fields.grid;
      const cpu = params.solidObstacles ? voxelizeCpu(placed.colliders, g, spacing(g)) : new Uint32Array(fields.n);
      voxelizeGroundCpu(fields.ground, cpu);
      let mismatches = 0;
      let solid = 0;
      let ground = 0;
      for (let i = 0; i < fields.n; i++) {
        if (cpu[i] !== fields.mask[i]) mismatches++;
        if (fields.mask[i]) solid++;
        if (isGroundMask(fields.mask[i]!)) ground++;
      }
      let groundRowMismatches = 0;
      for (let k = 0; k < g.nz; k++) for (let i = 0; i < g.nx; i++) {
        if (fields.cellData.groundRow[k * g.nx + i] !== groundCellRows(fields.ground, i, k)) groundRowMismatches++;
      }
      return {
        cells: fields.n, solid, ground, mismatches, colliders: placed.colliders.map((c) => c.name),
        columns: g.nx * g.nz, groundRowMismatches,
      };
    },
    async voxelParity(cases) {
      const { device, asset, placed: live } = res();
      const spec = voxelizeModule();
      const vox = await createVoxelizer(device, live.colliders, await compileShaderModule(device, spec.name, spec.parts));
      const out: VoxelParity[] = [];
      try {
        for (const c of cases) {
          const grid = gridById(c.gridId);
          const h = spacing(grid);
          const n = grid.nx * grid.ny * grid.nz;
          const ground = volumeGround(c.terrain, c.rise, grid);
          const placed = placeYard(yardOf(params.scene, asset, grid), ground);
          vox.setColliders(placed.colliders);
          const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
          const solidBuf = device.createBuffer({ label: 'parity mask', size: n * 4, usage });
          const heights = device.createBuffer({ label: 'parity ground', size: ground.heights.byteLength, usage });
          device.queue.writeBuffer(heights, 0, ground.heights);
          try {
            const gpu = await vox.run(solidBuf, grid, h, true, ground.flat ? null : { heights });
            const cpu = voxelizeGroundCpu(ground, voxelizeCpu(placed.colliders, grid, h));
            let mismatches = 0, solid = 0, groundCells = 0, maxStairGap = 0;
            for (let i = 0; i < n; i++) {
              if (gpu[i] !== cpu[i]) mismatches++;
              if (gpu[i]) solid++;
              if (gpu[i] === VOL_TERRAIN_MASK) groundCells++;
            }
            if (!ground.flat) {
              for (let k = 0; k < grid.nz; k++) for (let i = 0; i < grid.nx; i++) {
                const H = ground.heights[k * grid.nx + i]!;
                const rows = groundCellRows(ground, i, k);
                maxStairGap = Math.max(maxStairGap, Math.abs(rows * h[1] - H));
              }
            }
            out.push({ ...c, cells: n, solid, ground: groundCells, mismatches, maxStairGap, halfCell: h[1] / 2 });
          } finally {
            solidBuf.destroy();
            heights.destroy();
          }
        }
      } finally {
        vox.destroy();
      }
      return out;
    },
    async groundCheck(points) {
      const r = res();
      const depth = await r.renderer.readDepth();
      if (!depth) throw new Error('groundCheck: no yard view on screen');
      const f = r.fields;
      const g = f.grid;
      const [hx, hy, hz] = spacing(g);
      const { viewProj, invViewProj } = camera.viewProj(depth.width / depth.height);
      const xf = (m: Float32Array, v: readonly number[]) =>
        [0, 1, 2, 3].map((row) => v.reduce((s, vc, c) => s + m[c * 4 + row]! * vc, 0));
      let visible = 0, maxError = 0, maskMismatches = 0;
      for (const [x, z] of points) {
        const P = [x, groundAt(f.ground, x, z), z];
        const clip = xf(viewProj, [...P, 1]);
        if (clip[3]! <= 0) continue;
        const px = Math.floor(((clip[0]! / clip[3]! + 1) / 2) * depth.width);
        const py = Math.floor(((1 - clip[1]! / clip[3]!) / 2) * depth.height);
        if (px < 0 || py < 0 || px >= depth.width || py >= depth.height) continue;
        const d = depth.data[py * depth.width + px]!;
        if (d >= 1) continue;
        const ndc = [((px + 0.5) / depth.width) * 2 - 1, 1 - ((py + 0.5) / depth.height) * 2, d, 1];
        const w = xf(invViewProj, ndc);
        const Q = [w[0]! / w[3]!, w[1]! / w[3]!, w[2]! / w[3]!];
        // Behind an object: the pixel shows something else than the ground there.
        if (Math.hypot(Q[0]! - P[0]!, Q[1]! - P[1]!, Q[2]! - P[2]!) > 0.3) continue;
        visible++;
        maxError = Math.max(maxError, Math.abs(Q[1]! - groundAt(f.ground, Q[0]!, Q[2]!)));
        const i = Math.max(0, Math.min(g.nx - 1, Math.floor(Q[0]! / hx)));
        const k = Math.max(0, Math.min(g.nz - 1, Math.floor(Q[2]! / hz)));
        let rows = 0;
        while (rows < g.ny && isGroundMask(f.mask[(k * g.ny + rows) * g.nx + i]!)) rows++;
        if (Math.abs(rows * hy - f.ground.heights[k * g.nx + i]!) > hy / 2 + 1e-6) maskMismatches++;
      }
      return { visible, asked: points.length, maxError, maskMismatches };
    },
    walk(seconds) {
      const dt = 1 / 60;
      for (let t = 0; t < seconds; t += dt) camera.update({ ...NO_INPUT, forward: 1 }, dt);
      const [x, y, z] = camera.walkPos;
      return { x, z, eyeAboveGround: y - camera.groundY(x, z) };
    },
    probe: () => {
      const r = res();
      return probeVolume(r.device, r.probe, r.fields, r.renderer.state, params, r.sim.time, probeTree(params, r.placed));
    },
    snapshot: () => app.snapshot(),
    readAt(x, y, z) {
      const r = res();
      return r.readout.read(r.fields, { x, y, z });
    },
    autoRange: () => hooks.scales.measureAuto(params.sideField, () => app.run(1, 1 / 60)),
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
    async importModel(name, base64) {
      const r = hooks.importFile(name, Uint8Array.from(atob(base64), (c) => c.charCodeAt(0)));
      await hooks.applySolids();
      return r;
    },
  };

  // Publish once the first device is ready; a failed start sets `__wmVolumeError`.
  void app.whenGeneration(1).then(() => { window.__wmVolume = api; });
}
