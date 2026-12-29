import { volumeGrid, volumeQAmb, volumeSpacing, type VolumeParams } from './params';
import { cellCount, type VolumeGrid, VOLUME_DOMAIN, VOL_BYTES } from './grid';
import { volPressureHierarchy } from './pressure';
import { countSolid } from './voxelize';
import {
  accWetBufferSlots, packCellData, skinByteOffset, solidBufferWords, surfaceInit, surfaceStateKey, wetBufferSlots,
  type CellData,
} from '../physics/cellData';
import { volumeCellData, volumeCellDataKey, volumeCellGrid, type VolCrown } from './cellData';
import { volumeGround, type VolumeGround } from './terrain';
import { windField, windVector } from '../physics/wind';
import { spreadPoint } from '../sim/droplets';

export interface VolPressureLevel {
  nx: number;
  ny: number;
  nz: number;
  p0: GPUBuffer;
  p1: GPUBuffer;
  rhs: GPUBuffer;
  graph: GPUBuffer;
  uniform: GPUBuffer;
}

/** How long a sprayed parcel stays in the air, roughly (s): the default run settles near this many seconds of spray. */
const FLIGHT_SECONDS = 2;

/**
 * GPU buffers of the yard volume. Sizes are exactly the rows of
 * `volumeBufferTable` (src/volume/grid.ts), which `main.ts` checks against the
 * adapter before calling this.
 */
export interface VolumeFields {
  grid: VolumeGrid;
  n: number;
  vel0: GPUBuffer;
  vel1: GPUBuffer;
  T0: GPUBuffer;
  T1: GPUBuffer;
  q0: GPUBuffer;
  q1: GPUBuffer;
  accQT: GPUBuffer;
  accM: GPUBuffer;
  /**
   * Ground wetness per floor cell (`k * nx + i`) and its accumulator; then
   * canopy water per cell and the skin temperature per floor cell
   * (src/physics/cellData.ts).
   */
  wet: GPUBuffer;
  accWet: GPUBuffer;
  /** Wetness slots at the start of `wet` (one per floor cell). */
  surfaceSlots: number;
  floorSlots: number;
  /** Per cell (ν_t, |ω|) and coalescence pairing; per drop, its partner. */
  turb: GPUBuffer;
  coalCells: GPUBuffer;
  partner: GPUBuffer;
  /**
   * Solid mask, one `u32` per cell: 0 fluid, `id + 1` inside collider `id`,
   * VOL_TERRAIN_MASK in the ground (src/volume/voxelize.ts), then the static
   * cell data (src/physics/cellData.ts).
   */
  solid: GPUBuffer;
  /** The ground on this grid (src/volume/terrain.ts) and its height table on the GPU (one f32 per column). */
  ground: VolumeGround;
  groundHeights: GPUBuffer;
  /** CPU copy of the cell data after the mask. */
  cellData: CellData;
  /** CPU copy of `solid` (the pressure graphs, the probe and walk collision read it). */
  mask: Uint32Array<ArrayBuffer>;
  solidCells: number;
  pressure: VolPressureLevel[];
  drops: GPUBuffer;
  dropCounter: GPUBuffer;
  /** Zero every field to ambient; the mask is left as it is. */
  reset: (queue: GPUQueue, p: VolumeParams) => void;
  /** As many parcels as a run of `p` keeps in the air, spread over the yard (startup benchmark). */
  fillDrops: (queue: GPUQueue, p: VolumeParams) => void;
  /**
   * Adopt `mask` (already in `solid` on the GPU: the voxelizer wrote it, or
   * pass `upload`) and rebuild the pressure graphs around it.
   */
  setMask: (queue: GPUQueue, mask: Uint32Array<ArrayBuffer>, upload?: boolean) => void;
  /** The trees changed: their crowns enter the cell data with the next {@link setMask}. */
  setCrowns: (crowns: readonly VolCrown[]) => void;
  /**
   * Before a step: rewrite the cell data when the canopy or sun settings
   * changed, and start the ground skin in equilibrium with the sun when it (or
   * what stands in it) is not what the last step had, or the surface energy
   * balance was turned on. Comparing with the last step, not the last edit,
   * makes a replay of a run whose user tried several scenes while paused match.
   */
  sync: (queue: GPUQueue, p: VolumeParams) => void;
  destroy: () => void;
}

export function createVolumeFields(
  device: GPUDevice, p: VolumeParams, initialCrowns: readonly VolCrown[] = [], groundIn: VolumeGround | null = null,
): VolumeFields {
  let crowns = initialCrowns;
  const grid = volumeGrid(p);
  const ground = groundIn ?? volumeGround(p.terrain, p.terrainRise, grid);
  if (ground.nx !== grid.nx || ground.ny !== grid.ny || ground.nz !== grid.nz) throw new Error('createVolumeFields: ground is for another grid');
  const n = cellCount(grid);
  const floor = grid.nx * grid.nz;
  const cellGrid = volumeCellGrid(grid);
  const wetSlots = wetBufferSlots(cellGrid, floor);
  const accWetSlots = accWetBufferSlots(cellGrid, floor);
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const all: GPUBuffer[] = [];
  const mk = (label: string, size: number) => {
    const b = device.createBuffer({ label, size, usage });
    all.push(b);
    return b;
  };
  // All fluid until the voxelizer has run (src/volume/main.ts `applySolids`).
  const empty = new Uint32Array(n);
  const h = volumeSpacing(p);
  const pressure = volPressureHierarchy(grid.nx, grid.ny, grid.nz, h, empty).map((lv, i) => {
    const c = lv.nx * lv.ny * lv.nz;
    const graph = mk(`vol graph L${i}`, lv.nodes.byteLength);
    const uniform = device.createBuffer({
      label: `vol level L${i}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    all.push(uniform);
    device.queue.writeBuffer(graph, 0, lv.nodes);
    device.queue.writeBuffer(uniform, 0, new Uint32Array([lv.nx, lv.ny, lv.nz, 0]));
    return {
      nx: lv.nx, ny: lv.ny, nz: lv.nz,
      p0: mk(`vol p0 L${i}`, c * 4), p1: mk(`vol p1 L${i}`, c * 4), rhs: mk(`vol rhs L${i}`, c * 4),
      graph, uniform,
    };
  });

  const f: VolumeFields = {
    grid,
    n,
    vel0: mk('vol vel0', n * VOL_BYTES.vel),
    vel1: mk('vol vel1', n * VOL_BYTES.vel),
    T0: mk('vol T0', n * 4),
    T1: mk('vol T1', n * 4),
    q0: mk('vol q0', n * 4),
    q1: mk('vol q1', n * 4),
    accQT: mk('vol accQT', n * VOL_BYTES.accQT),
    accM: mk('vol accM', n * VOL_BYTES.accM),
    wet: mk('vol wet', wetSlots * 4),
    accWet: mk('vol accWet', accWetSlots * 4),
    surfaceSlots: floor,
    floorSlots: floor,
    turb: mk('vol turb', n * VOL_BYTES.turb),
    coalCells: mk('vol coal cells', n * VOL_BYTES.coalCell),
    partner: mk('vol coal partner', p.maxDroplets * 4),
    solid: mk('vol solid', solidBufferWords(cellGrid) * 4),
    ground,
    groundHeights: mk('vol ground heights', ground.heights.byteLength),
    cellData: volumeCellData(p, grid, empty, crowns, ground),
    mask: empty,
    solidCells: 0,
    pressure,
    drops: mk('vol droplets', p.maxDroplets * VOL_BYTES.droplet),
    dropCounter: mk('vol drop counter', 4),
    reset,
    fillDrops(queue, params) {
      const rate = params.emitters.reduce((sum, em) => sum + (em.type === 'water' ? em.rate : 0), 0);
      const count = Math.min(params.maxDroplets, Math.ceil(rate * params.parcelScale * FLIGHT_SECONDS));
      const words = VOL_BYTES.droplet / 4;
      const data = new Float32Array(params.maxDroplets * words);
      for (let i = 0; i < count; i++) {
        const [x, y, z] = spreadPoint(i);
        // Droplet (dim3.wgsl): pos, radius, vel, mult.
        data.set([x * VOLUME_DOMAIN.w, y * VOLUME_DOMAIN.h, z * VOLUME_DOMAIN.d, 3e-4, 0, -2, 0, 1], i * words);
      }
      queue.writeBuffer(f.drops, 0, data);
    },
    setMask,
    setCrowns: (next) => { crowns = next; },
    sync,
    destroy: () => { for (const b of all) b.destroy(); },
  };

  device.queue.writeBuffer(f.groundHeights, 0, ground.heights);

  // The last params the cell data was written for (a mask change rewrites it too).
  let cellParams: VolumeParams = p;
  let writtenCells = '';
  let surfaceKey = 'off';
  /** What stood in the sun at the last step (or reset). */
  let stepped = { mask: empty, crowns };
  /** No step was made since the reset: a mask that arrives now is the one the run starts with. */
  let fresh = false;
  const sameScene = (): boolean => (stepped.mask === f.mask || stepped.mask.every((v, i) => v === f.mask[i]))
    && (stepped.crowns === crowns || JSON.stringify(stepped.crowns) === JSON.stringify(crowns));

  function writeCellData(queue: GPUQueue, params: VolumeParams): void {
    f.cellData = volumeCellData(params, grid, f.mask, crowns, ground);
    queue.writeBuffer(f.solid, n * 4, packCellData(cellGrid, f.cellData));
    cellParams = params;
    writtenCells = volumeCellDataKey(params);
  }

  /** The ground skin and, with the soil column on, the soil under it (src/physics/cellData.ts). */
  function writeSurface(queue: GPUQueue, params: VolumeParams): void {
    queue.writeBuffer(f.wet, skinByteOffset(cellGrid, floor), surfaceInit(f.cellData.sw, params, volumeQAmb(params)));
    surfaceKey = surfaceStateKey(params);
  }

  /** With wind, the run starts with it already blowing through the yard. */
  function writeWind(queue: GPUQueue, params: VolumeParams): void {
    const wind = windVector(params);
    if (wind.x === 0 && wind.z === 0) return;
    const vel = windField(wind, f.mask, 4);
    for (const b of [f.vel0, f.vel1]) queue.writeBuffer(b, 0, vel);
  }

  function setMask(queue: GPUQueue, mask: Uint32Array<ArrayBuffer>, upload = false): void {
    if (mask.length !== n) throw new Error(`setMask: ${mask.length} cells, grid has ${n}`);
    f.mask = mask;
    f.solidCells = countSolid(mask);
    if (upload) queue.writeBuffer(f.solid, 0, mask);
    volPressureHierarchy(grid.nx, grid.ny, grid.nz, h, mask).forEach((lv, i) => {
      queue.writeBuffer(pressure[i]!.graph, 0, lv.nodes);
    });
    // Crowns and shade follow the new mask; the ground skin at the next step (sync).
    writeCellData(queue, cellParams);
    if (fresh) writeWind(queue, cellParams);
  }

  function sync(queue: GPUQueue, params: VolumeParams): void {
    fresh = false;
    let sunChanged = !sameScene();
    stepped = { mask: f.mask, crowns };
    if (volumeCellDataKey(params) !== writtenCells) {
      writeCellData(queue, params);
      sunChanged = true;
    }
    const key = surfaceStateKey(params);
    if (key !== 'off' && (key !== surfaceKey || sunChanged)) writeSurface(queue, params);
    surfaceKey = key;
  }

  function reset(queue: GPUQueue, params: VolumeParams): void {
    const t = new Float32Array(n).fill(params.tAmb);
    const q = new Float32Array(n).fill(volumeQAmb(params));
    for (const b of [f.vel0, f.vel1]) queue.writeBuffer(b, 0, new Float32Array(n * 4));
    for (const b of [f.T0, f.T1]) queue.writeBuffer(b, 0, t);
    for (const b of [f.q0, f.q1]) queue.writeBuffer(b, 0, q);
    queue.writeBuffer(f.accQT, 0, new Int32Array(n * 2));
    queue.writeBuffer(f.accM, 0, new Int32Array(n * 3));
    queue.writeBuffer(f.wet, 0, new Float32Array(wetSlots));
    queue.writeBuffer(f.accWet, 0, new Int32Array(accWetSlots));
    queue.writeBuffer(f.turb, 0, new Float32Array(n * 2));
    writeCellData(queue, params);
    writeSurface(queue, params);
    stepped = { mask: f.mask, crowns };
    writeWind(queue, params);
    fresh = true;
    for (const lv of pressure) {
      const z = new Float32Array(lv.nx * lv.ny * lv.nz);
      queue.writeBuffer(lv.p0, 0, z);
      queue.writeBuffer(lv.p1, 0, z);
      queue.writeBuffer(lv.rhs, 0, z);
    }
    queue.writeBuffer(f.drops, 0, new ArrayBuffer(params.maxDroplets * VOL_BYTES.droplet));
    queue.writeBuffer(f.dropCounter, 0, new Uint32Array(1));
  }

  return f;
}
