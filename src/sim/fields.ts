import { cellSize, qAmb, type Params } from './params';
import { sceneKey } from '../scene/objects';
import { MAX_SOLIDS, N_SOLID_FACES, rasterizeSolids, sceneObjects, type SolidLayout } from './solids';
import { pressureHierarchy } from './pressure';
import {
  accWetBufferSlots, packCellData, skinByteOffset, solidBufferWords, surfaceInit, surfaceStateKey, wetBufferSlots,
  type CellData,
} from '../physics/cellData';
import { windField, windVector } from '../physics/wind';
import { cellDataKey, sliceCellData, sliceGrid } from './cellData';

export interface PressureLevel {
  nx: number;
  ny: number;
  p0: GPUBuffer;
  p1: GPUBuffer;
  rhs: GPUBuffer;
  graph: GPUBuffer;
  uniform: GPUBuffer;
}

/** Wetness slots after the `nx` ground columns: room for the faces of every solid id. */
export const SOLID_WET_SLOTS = MAX_SOLIDS * N_SOLID_FACES;

export interface Fields {
  n: number;
  vel0: GPUBuffer;
  vel1: GPUBuffer;
  T0: GPUBuffer;
  T1: GPUBuffer;
  q0: GPUBuffer;
  q1: GPUBuffer;
  p0: GPUBuffer;
  p1: GPUBuffer;
  div: GPUBuffer;
  pressure: PressureLevel[];
  /** Scatter accumulator for humidity and temperature, interleaved `[q, T]` per cell. */
  accQT: GPUBuffer;
  accM: GPUBuffer;
  /**
   * Surface wetness: `nx` ground columns, then {@link SOLID_WET_SLOTS} solid
   * faces (`nx + id * 2 + face`, face 0 = left wall, 1 = right wall); then
   * canopy water per cell (kg/m³) and the ground skin temperature per column
   * (°C) — src/physics/cellData.ts.
   */
  wet: GPUBuffer;
  /** Fixed-point accumulator with the same layout as {@link Fields.wet}. */
  accWet: GPUBuffer;
  /** Wetness slots at the start of `wet`: `nx + SOLID_WET_SLOTS`. */
  surfaceSlots: number;
  /** Ground columns (`nx`). */
  floorSlots: number;
  /** Per cell (ν_t, |ω|), written by the eddy-viscosity pass. */
  turb: GPUBuffer;
  /** Per cell [parked drop, count]: coalescence pairing. */
  coalCells: GPUBuffer;
  /** Slow-decay integral of surface humidity + splash deposition per ground column. */
  qDep: GPUBuffer;
  /**
   * Solid mask, one `u32` per cell: 0 fluid, `id + 1` inside solid `id` (see
   * `sim/solids.ts`), then the static cell data (src/physics/cellData.ts).
   */
  solid: GPUBuffer;
  /**
   * CPU copy of what `solid` holds. Every {@link Fields.writeSolids} replaces
   * the object, so the scene can compare identity to re-upload the boxes it draws.
   */
  solids: SolidLayout;
  /** CPU copy of the cell data after the mask. */
  cellData: CellData;
  h: number;
  reset: (queue: GPUQueue, params: Params) => void;
  /** Re-rasterize the mask, pressure levels and cell data from `params` (scene, domain, grid, toggle, terrain, sun). */
  writeSolids: (queue: GPUQueue, params: Params) => void;
  /** The mask as `params` has it now, for a picture between steps: {@link Fields.writeSolids} if it changed. */
  show: (queue: GPUQueue, params: Params) => void;
  /**
   * Before a step. Rewrite whatever of the mask / cell data `params` changed
   * since the last write (cheap when nothing did), start the ground skin in
   * equilibrium with the sun when it changed or the surface energy balance was
   * turned on, and dry the walls of objects that changed. What it does depends
   * on the parameters at the last step and at this one, not on what was shown
   * in between, so a replay that jumps from one to the other ends up the same.
   */
  sync: (queue: GPUQueue, params: Params) => void;
  destroy: () => void;
}

/** What shades the ground and shapes it, besides the grid size and the obstacle toggle. */
const groundKey = (p: Params): string =>
  [p.domainW, p.domainH, p.terrain, p.terrainRise, sceneKey(p.scene)].join('|');
/** What the mask depends on besides the grid size. */
const maskKey = (p: Params): string => `${p.solidObstacles}|${groundKey(p)}`;

export function createFields(device: GPUDevice, p: Params): Fields {
  const n = p.nx * p.ny;
  const usage =
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const mk = (size: number) => device.createBuffer({ size, usage });
  const wetLen = p.nx + SOLID_WET_SLOTS;
  const grid = sliceGrid(p);
  const wetSlots = wetBufferSlots(grid, wetLen);
  const accWetSlots = accWetBufferSlots(grid, wetLen);
  const solids = rasterizeSolids(p);
  const pressure = pressureHierarchy(p.nx, p.ny, solids.mask).map((level): PressureLevel => {
    const count = level.nx * level.ny;
    const graph = mk(level.nodes.byteLength);
    const uniform = device.createBuffer({
      size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(graph, 0, level.nodes);
    device.queue.writeBuffer(uniform, 0, new Uint32Array([level.nx, level.ny, 0, 0]));
    return {
      nx: level.nx, ny: level.ny,
      p0: mk(count * 4), p1: mk(count * 4), rhs: mk(count * 4), graph, uniform,
    };
  });

  const finest = pressure[0]!;
  const fields: Fields = {
    n,
    vel0: mk(n * 8),
    vel1: mk(n * 8),
    T0: mk(n * 4),
    T1: mk(n * 4),
    q0: mk(n * 4),
    q1: mk(n * 4),
    p0: finest.p0,
    p1: finest.p1,
    div: finest.rhs,
    pressure,
    accQT: mk(n * 8),
    accM: mk(n * 8),
    wet: mk(wetSlots * 4),
    accWet: mk(accWetSlots * 4),
    surfaceSlots: wetLen,
    floorSlots: p.nx,
    turb: mk(n * 8),
    coalCells: mk(n * 8),
    qDep: mk(p.nx * 4),
    solid: mk(solidBufferWords(grid) * 4),
    solids,
    cellData: sliceCellData(p, solids),
    h: cellSize(p),
    reset,
    writeSolids,
    show,
    sync,
    destroy,
  };

  let writtenMask = '';
  let writtenCells = '';
  /** The ground, the sun on it and the objects at the last step (or reset). */
  let steppedGround = groundKey(p);
  let steppedMask = maskKey(p);
  let steppedCells = cellDataKey(p);
  let steppedScene = sceneObjects(p);
  let surfaceKey = 'off';

  function writeCellData(queue: GPUQueue, params: Params): void {
    fields.cellData = sliceCellData(params, fields.solids);
    queue.writeBuffer(fields.solid, n * 4, packCellData(grid, fields.cellData));
    writtenCells = cellDataKey(params);
  }

  function writeSolids(queue: GPUQueue, params: Params): void {
    if (params.nx !== finest.nx || params.ny !== finest.ny) {
      throw new Error('writeSolids: grid size changed; rebuild Fields first');
    }
    fields.solids = rasterizeSolids(params);
    queue.writeBuffer(fields.solid, 0, fields.solids.mask);
    pressureHierarchy(params.nx, params.ny, fields.solids.mask).forEach((level, i) => {
      queue.writeBuffer(fields.pressure[i]!.graph, 0, level.nodes);
    });
    writtenMask = maskKey(params);
    writeCellData(queue, params);
  }

  /**
   * Ground skin at equilibrium with the current sunlight (`wet` skin slots)
   * and, with the soil column on, the soil under it at its starting state.
   */
  function writeSurface(queue: GPUQueue, params: Params): void {
    queue.writeBuffer(fields.wet, skinByteOffset(grid, wetLen), surfaceInit(fields.cellData.sw, params, qAmb(params)));
    surfaceKey = surfaceStateKey(params);
  }

  function show(queue: GPUQueue, params: Params): void {
    if (params.nx === finest.nx && params.ny === finest.ny && maskKey(params) !== writtenMask) writeSolids(queue, params);
  }

  /** Walls that are new, gone or changed since the last step start dry: their slots held another wall's water. */
  function dryChangedWalls(queue: GPUQueue, params: Params): void {
    const next = sceneObjects(params);
    for (let id = 0; id < Math.min(MAX_SOLIDS, Math.max(next.length, steppedScene.length)); id++) {
      if (JSON.stringify(next[id]) === JSON.stringify(steppedScene[id])) continue;
      queue.writeBuffer(fields.wet, (params.nx + id * N_SOLID_FACES) * 4, new Float32Array(N_SOLID_FACES));
    }
    steppedScene = next;
  }

  function sync(queue: GPUQueue, params: Params): void {
    const [ground, mask, cells] = [groundKey(params), maskKey(params), cellDataKey(params)];
    if (ground !== steppedGround) dryChangedWalls(queue, params);
    // What `show` wrote since the last step does not count: the scene may be back as it was.
    const sunChanged = mask !== steppedMask || cells !== steppedCells;
    [steppedGround, steppedMask, steppedCells] = [ground, mask, cells];
    if (mask !== writtenMask) writeSolids(queue, params);
    else if (cells !== writtenCells) writeCellData(queue, params);
    const key = surfaceStateKey(params);
    if (key !== 'off' && (key !== surfaceKey || sunChanged)) writeSurface(queue, params);
    surfaceKey = key;
  }

  function reset(queue: GPUQueue, params: Params): void {
    const f = fields;
    const zeros2 = new Float32Array(n * 2);
    const tInit = new Float32Array(n).fill(params.tAmb);
    const qInit = new Float32Array(n).fill(qAmb(params));
    const zeros = new Float32Array(n);
    queue.writeBuffer(f.vel0, 0, zeros2);
    queue.writeBuffer(f.vel1, 0, zeros2);
    queue.writeBuffer(f.T0, 0, tInit);
    queue.writeBuffer(f.T1, 0, tInit);
    queue.writeBuffer(f.q0, 0, qInit);
    queue.writeBuffer(f.q1, 0, qInit);
    queue.writeBuffer(f.p0, 0, zeros);
    queue.writeBuffer(f.p1, 0, zeros);
    queue.writeBuffer(f.div, 0, zeros);
    queue.writeBuffer(f.accQT, 0, new Int32Array(n * 2));
    queue.writeBuffer(f.accM, 0, new Int32Array(n * 2));
    queue.writeBuffer(f.wet, 0, new Float32Array(wetSlots));
    queue.writeBuffer(f.accWet, 0, new Int32Array(accWetSlots));
    queue.writeBuffer(f.qDep, 0, new Float32Array(params.nx));
    queue.writeBuffer(f.turb, 0, new Float32Array(n * 2));
    // Domain size, the obstacle toggle, terrain and sun can change without a
    // grid rebuild.
    writeSolids(queue, params);
    [steppedGround, steppedMask, steppedCells] = [groundKey(params), maskKey(params), cellDataKey(params)];
    steppedScene = sceneObjects(params);
    writeSurface(queue, params);
    // With wind, the run starts with it already blowing through the domain.
    const wind = windVector(params);
    if (wind.x !== 0) {
      const vel = windField(wind, f.solids.mask, 2);
      queue.writeBuffer(f.vel0, 0, vel);
      queue.writeBuffer(f.vel1, 0, vel);
    }
  }

  function destroy(): void {
    const f = fields;
    for (const b of [
      f.vel0, f.vel1, f.T0, f.T1, f.q0, f.q1,
      f.accQT, f.accM, f.wet, f.accWet, f.qDep, f.solid, f.turb, f.coalCells,
    ]) {
      b.destroy();
    }
    for (const level of f.pressure) {
      for (const b of [level.p0, level.p1, level.rhs, level.graph, level.uniform]) b.destroy();
    }
  }

  return fields;
}
