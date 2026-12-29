import { createReadbackBuffer, readMappedBuffer } from '../gpu/readback';
import type { VolumeFields } from './fields';
import { MAX_TREES } from './yardScene';
import { volumeSpacing, type VolumeParams } from './params';
import { windVector } from '../physics/wind';
import { volProjectedDivergence } from './pressure';
import { isGroundMask } from './terrain';

/**
 * On-demand field readback for the HUD (about once a second) and the headless
 * acceptance run. Never every frame: the renderer reads the GPU buffers
 * directly. Everything here is measured, nothing is drawn from it.
 */
export interface VolumeProbe {
  time: number;
  finite: boolean;
  minT: number;
  maxSpeed: number;
  maxDivergence: number;
  /**
   * Outflow front from the first water emitter along the ground (mean of the
   * two lowest air rows of each column, above the terrain): furthest distance
   * (m) in each direction where the outward velocity component exceeds
   * {@link FRONT_SPEED}. Velocities here and in `outflow2m` are relative to
   * the ambient wind: what the spray adds to it.
   */
  front: { px: number; mx: number; pz: number; mz: number };
  /** Outward ground speed (m/s) 2 m from the source in +x and +z. */
  outflow2m: { px: number; pz: number };
  /** Coldest ground-row deficit (K below ambient) within 1.5 m of the source. */
  coolingAtSource: number;
  /**
   * Hero tree, along the unit vector from the source to the tree: ground wind
   * (m/s, mean of the two lowest air rows) and wind 1 m above its base beside the trunk, and
   * crown sway (m). Positive = pushed away from the source (the outflow);
   * negative = drawn toward it (entrainment). Null in a scene without trees.
   */
  tree: { ground: number; wind: number; sway: number } | null;
  /**
   * |u| inside solid cells (the terrain's included; `ground` of them), and the
   * largest velocity into a solid face from its fluid neighbour.
   */
  solid: { cells: number; ground: number; maxInside: number; maxIntoFace: number };
  /** Live parcels in the pool. */
  liveDrops: number;
  /**
   * Spray against solids and the ground: live parcels whose cell is solid
   * (`update` kills a parcel the substep it enters one, so 0), and the ground
   * columns it has wetted (wetness above {@link WET_MIN}) with the farthest
   * one's distance (m) from the first water emitter.
   */
  spray: { inSolid: number; wetColumns: number; wetReach: number };
}

export const FRONT_SPEED = 0.15;
/** Ground wetness that counts as wet in {@link VolumeProbe.spray}. */
export const WET_MIN = 1e-3;

/** The tree the probe watches: its foot (m) and its index in the renderer's tree table. */
export interface ProbeTree { x: number; z: number; index: number }

export interface ProbeBuffers {
  vel: GPUBuffer;
  t: GPUBuffer;
  solid: GPUBuffer;
  state: GPUBuffer;
  drops: GPUBuffer;
  wet: GPUBuffer;
  destroy: () => void;
}

export function createProbeBuffers(device: GPUDevice, f: VolumeFields, maxDroplets: number): ProbeBuffers {
  const b = {
    vel: createReadbackBuffer(device, f.n * 16),
    t: createReadbackBuffer(device, f.n * 4),
    solid: createReadbackBuffer(device, f.n * 4),
    state: createReadbackBuffer(device, MAX_TREES * 4 * 4),
    drops: createReadbackBuffer(device, maxDroplets * 32),
    wet: createReadbackBuffer(device, f.grid.nx * f.grid.nz * 4),
  };
  return { ...b, destroy: () => Object.values(b).forEach((x) => x.destroy()) };
}

export async function probeVolume(
  device: GPUDevice, bufs: ProbeBuffers, f: VolumeFields, treeState: GPUBuffer, p: VolumeParams, time: number,
  hero: ProbeTree | null,
): Promise<VolumeProbe> {
  const enc = device.createCommandEncoder({ label: 'vol probe' });
  enc.copyBufferToBuffer(f.vel0, 0, bufs.vel, 0, f.n * 16);
  enc.copyBufferToBuffer(f.T0, 0, bufs.t, 0, f.n * 4);
  enc.copyBufferToBuffer(f.solid, 0, bufs.solid, 0, f.n * 4);
  enc.copyBufferToBuffer(treeState, 0, bufs.state, 0, MAX_TREES * 16);
  enc.copyBufferToBuffer(f.drops, 0, bufs.drops, 0, p.maxDroplets * 32);
  enc.copyBufferToBuffer(f.wet, 0, bufs.wet, 0, f.grid.nx * f.grid.nz * 4);
  device.queue.submit([enc.finish()]);

  const [vel, T, solid, state, drops, wet] = await Promise.all([
    readMappedBuffer(bufs.vel, (m) => new Float32Array(m.slice(0))),
    readMappedBuffer(bufs.t, (m) => new Float32Array(m.slice(0))),
    readMappedBuffer(bufs.solid, (m) => new Uint32Array(m.slice(0))),
    readMappedBuffer(bufs.state, (m) => new Float32Array(m.slice(0))),
    readMappedBuffer(bufs.drops, (m) => new Float32Array(m.slice(0))),
    readMappedBuffer(bufs.wet, (m) => new Float32Array(m.slice(0))),
  ]);
  return analyse(vel, T, solid, state, drops, wet, f, p, time, hero);
}

export function analyse(
  vel: Float32Array, T: Float32Array, solid: Uint32Array, state: Float32Array, drops: Float32Array,
  wet: Float32Array, f: VolumeFields, p: VolumeParams, time: number, hero: ProbeTree | null,
): VolumeProbe {
  const { nx, ny, nz } = f.grid;
  const h = volumeSpacing(p);
  const idx = (i: number, j: number, k: number) => (k * ny + j) * nx + i;
  let finite = true;
  let minT = Infinity;
  let maxSpeed = 0;
  for (let c = 0; c < f.n; c++) {
    const vx = vel[c * 4]!, vy = vel[c * 4 + 1]!, vz = vel[c * 4 + 2]!;
    if (!Number.isFinite(vx + vy + vz + T[c]!)) { finite = false; continue; }
    minT = Math.min(minT, T[c]!);
    maxSpeed = Math.max(maxSpeed, Math.hypot(vx, vy, vz));
  }

  const src = p.emitters.find((e) => e.type === 'water') ?? p.emitters[0];
  const si = src ? Math.min(nx - 1, Math.floor(src.x / h[0])) : Math.floor(nx / 2);
  const sk = src ? Math.min(nz - 1, Math.floor(src.z / h[2])) : Math.floor(nz / 2);
  /** First air row of column (i, k): 0 on flat ground, above the terrain (src/physics/cellData.ts). */
  const gr = (i: number, k: number) => Math.min(ny - 2, f.cellData.groundRow[k * nx + i] ?? 0);
  /** Ground-layer velocity component `axis` at (i, k): mean of the column's two lowest air rows. */
  const ground = (i: number, k: number, axis: number) =>
    0.5 * (vel[idx(i, gr(i, k), k) * 4 + axis]! + vel[idx(i, gr(i, k) + 1, k) * 4 + axis]!);
  const isSolid = (i: number, j: number, k: number) =>
    i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && solid[idx(i, j, k)] !== 0;

  const wind = windVector(p);
  const ambient = (axis: number) => (axis === 0 ? wind.x : wind.z);

  /** Furthest ground cell along a ray from the source whose outward speed exceeds FRONT_SPEED. */
  function front(di: number, dk: number): number {
    const axis = di !== 0 ? 0 : 2;
    const sign = di !== 0 ? di : dk;
    const step = di !== 0 ? h[0] : h[2];
    let last = 0;
    for (let s = 1; ; s++) {
      const i = si + di * s;
      const k = sk + dk * s;
      if (i < 0 || k < 0 || i >= nx || k >= nz) break;
      if (isSolid(i, gr(i, k), k)) continue;
      if (sign * (ground(i, k, axis) - ambient(axis)) > FRONT_SPEED) last = s;
    }
    return last * step;
  }
  const at = (dist: number, di: number, dk: number) => {
    const s = Math.round(dist / (di !== 0 ? h[0] : h[2]));
    const i = Math.max(0, Math.min(nx - 1, si + di * s));
    const k = Math.max(0, Math.min(nz - 1, sk + dk * s));
    const axis = di !== 0 ? 0 : 2;
    return (di !== 0 ? di : dk) * (ground(i, k, axis) - ambient(axis));
  };

  let cooling = 0;
  const r = 1.5;
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    if (Math.hypot((i - si) * h[0], (k - sk) * h[2]) > r) continue;
    cooling = Math.max(cooling, p.tAmb - T[idx(i, gr(i, k), k)]!);
  }

  /** The hero tree's wind and sway, outward from the source. */
  function watch(tree: ProbeTree): NonNullable<VolumeProbe['tree']> {
    // A tree of an imported model may stand outside the yard.
    const tk = Math.max(0, Math.min(nz - 1, Math.floor(tree.z / h[2])));
    const tc = Math.max(0, Math.min(nx - 1, Math.floor(tree.x / h[0])));
    // Upstream of the trunk (−x, toward the default hose), two cells clear of
    // the bark: the cell touching it has its wall-normal velocity clamped.
    // `row(i)` is the row looked at in column i.
    const besideTrunk = (row: (i: number) => number) => {
      let i = tc;
      while (i > 0 && isSolid(i, row(i), tk)) i--;
      return Math.max(0, i - 1);
    };
    const tj = Math.min(ny - 1, gr(tc, tk) + Math.floor(1 / h[1]));
    const ti = besideTrunk(() => tj);
    const twx = vel[idx(ti, tj, tk) * 4]!;
    const twz = vel[idx(ti, tj, tk) * 4 + 2]!;
    const gi = besideTrunk((i) => gr(i, tk));
    const hs = tree.index * 4;
    const rx = tree.x - (src?.x ?? tree.x - 1);
    const rz = tree.z - (src?.z ?? tree.z);
    const rl = Math.hypot(rx, rz) || 1;
    const radial = (x: number, z: number) => (x * rx + z * rz) / rl;
    return {
      ground: radial(ground(gi, tk, 0), ground(gi, tk, 2)),
      wind: radial(twx, twz),
      sway: radial(state[hs + 2]!, state[hs + 3]!),
    };
  }

  let cells = 0, groundCells = 0, maxInside = 0, maxIntoFace = 0;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = idx(i, j, k);
    if (solid[c]) {
      cells++;
      if (isGroundMask(solid[c]!)) groundCells++;
      maxInside = Math.max(maxInside, Math.hypot(vel[c * 4]!, vel[c * 4 + 1]!, vel[c * 4 + 2]!));
      continue;
    }
    const v = [vel[c * 4]!, vel[c * 4 + 1]!, vel[c * 4 + 2]!] as const;
    if (isSolid(i + 1, j, k)) maxIntoFace = Math.max(maxIntoFace, v[0]);
    if (isSolid(i - 1, j, k)) maxIntoFace = Math.max(maxIntoFace, -v[0]);
    if (isSolid(i, j + 1, k)) maxIntoFace = Math.max(maxIntoFace, v[1]);
    if (isSolid(i, j - 1, k)) maxIntoFace = Math.max(maxIntoFace, -v[1]);
    if (isSolid(i, j, k + 1)) maxIntoFace = Math.max(maxIntoFace, v[2]);
    if (isSolid(i, j, k - 1)) maxIntoFace = Math.max(maxIntoFace, -v[2]);
  }

  // Droplet (dim3.wgsl): pos.xyz, radius, vel.xyz, mult; alive while mult > 0.
  let liveDrops = 0, inSolid = 0;
  for (let d = 0; d + 7 < drops.length; d += 8) {
    if (!(drops[d + 7]! > 0)) continue;
    liveDrops++;
    const i = Math.floor(drops[d]! / h[0]), j = Math.floor(drops[d + 1]! / h[1]), k = Math.floor(drops[d + 2]! / h[2]);
    if (isSolid(i, j, k)) inSolid++;
  }
  // Wetness: one slot per floor column (k · nx + i) at the start of `wet`.
  let wetColumns = 0, wetReach = 0;
  const sx = src ? src.x : 0.5 * nx * h[0];
  const sz = src ? src.z : 0.5 * nz * h[2];
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    if (!(wet[k * nx + i]! > WET_MIN)) continue;
    wetColumns++;
    wetReach = Math.max(wetReach, Math.hypot((i + 0.5) * h[0] - sx, (k + 0.5) * h[2] - sz));
  }

  return {
    time,
    finite,
    minT,
    maxSpeed,
    maxDivergence: volProjectedDivergence(vel, solid, nx, ny, nz, h),
    front: { px: front(1, 0), mx: front(-1, 0), pz: front(0, 1), mz: front(0, -1) },
    outflow2m: { px: at(2, 1, 0), pz: at(2, 0, 1) },
    coolingAtSource: cooling,
    tree: hero && watch(hero),
    solid: { cells, ground: groundCells, maxInside, maxIntoFace },
    liveDrops,
    spray: { inSolid, wetColumns, wetReach },
  };
}
