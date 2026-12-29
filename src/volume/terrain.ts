import { TERRAIN_RISE_MAX, terrainHeight, type TerrainKind } from '../sim/terrain';
import type { GltfPrimitive } from '../gltf/gltf';
import { DEFAULT_VOLUME_GRID, VOLUME_DOMAIN, gridById } from './grid';
import { EDGE_CLEAR, VOL_TERRAIN_MASK, type ColliderObject, type GridDims } from './voxelize';
import { primitiveTriangles, type YardObject, type YardScene, type YardTree } from './yardScene';

/**
 * Yard terrain: the slice's ground profiles (src/sim/terrain.ts: flat, slope,
 * hill, valley, with the same total rise) across the 32 m length of the yard,
 * the same at every z. The slice's side view is a cross-section of it.
 *
 * One table defines the ground for every consumer: the f32 height at the
 * centre of each (i, k) column of the current grid ({@link VolumeGround}).
 *
 * - The solver's mask (voxelize.wgsl `voxelize_terrain`, CPU twin
 *   {@link voxelizeGroundCpu}): cell (i, j, k) is ground when its centre is at
 *   or below the column's height, `(j + 0.5) · hy ≤ H(i, k)` in f32, which is
 *   exact on both sides (one correctly rounded product and a compare). The
 *   ground is a staircase of whole cells, nothing finer: no cut cells.
 * - The rendered ground (vol_scene.wgsl `vs_ground`), the camera
 *   (src/volume/camera.ts), the placement of the yard's objects and the
 *   emitters read the surface through those heights: bilinear between column
 *   centres ({@link groundAt}, twin of yard_bind.wgsl `ground_at`), level
 *   beyond the outermost centres. Every profile is level within 0.1 · W of
 *   both x ends and the same along z, so the surface is exactly the
 *   piecewise-linear line through the column heights.
 *
 * The staircase's top row in a column sits within half a cell of the drawn
 * surface at the column centre; check:volume measures both.
 */

export { MAX_COLLIDERS, VOL_TERRAIN_ID, VOL_TERRAIN_MASK } from './voxelize';

/** Height of a placed object's base is a whole number of the default grid's rows. */
const PLACE_SNAP = VOLUME_DOMAIN.h / gridById(DEFAULT_VOLUME_GRID).ny;

export interface VolumeGround extends GridDims {
  readonly kind: TerrainKind;
  /** Total rise (m), clamped to [0, TERRAIN_RISE_MAX]. */
  readonly rise: number;
  /** Cell spacing (m) per axis. */
  readonly h: readonly [number, number, number];
  /** f32 ground height (m) at each column centre ((i + 0.5) hx, (k + 0.5) hz), index k · nx + i. */
  readonly heights: Float32Array<ArrayBuffer>;
  /** No terrain: every height is 0 and the yard is the asset as authored. */
  readonly flat: boolean;
}

export function clampTerrainRise(rise: number): number {
  return Number.isFinite(rise) ? Math.max(0, Math.min(TERRAIN_RISE_MAX, rise)) : 0;
}

/** The ground of profile `kind` with total rise `rise` on grid `g`. */
export function volumeGround(kind: TerrainKind, rise: number, g: GridDims): VolumeGround {
  const h: [number, number, number] = [VOLUME_DOMAIN.w / g.nx, VOLUME_DOMAIN.h / g.ny, VOLUME_DOMAIN.d / g.nz];
  const r = clampTerrainRise(rise);
  const heights = new Float32Array(g.nx * g.nz);
  const flat = kind === 'flat' || r <= 0;
  if (!flat) {
    for (let i = 0; i < g.nx; i++) {
      const y = terrainHeight(kind, r, VOLUME_DOMAIN.w, (i + 0.5) * h[0]);
      for (let k = 0; k < g.nz; k++) heights[k * g.nx + i] = y;
    }
  }
  return { nx: g.nx, ny: g.ny, nz: g.nz, h, kind: flat ? 'flat' : kind, rise: flat ? 0 : r, heights, flat };
}

/**
 * Ground height (m) at world (x, z): bilinear between column centres, level
 * beyond the outermost ones (and outside the yard). Twin of yard_bind.wgsl
 * `ground_at`.
 */
export function groundAt(g: VolumeGround, x: number, z: number): number {
  if (g.flat) return 0;
  const gx = Math.max(0, Math.min(g.nx - 1, x / g.h[0] - 0.5));
  const gz = Math.max(0, Math.min(g.nz - 1, z / g.h[2] - 0.5));
  const i0 = Math.floor(gx);
  const k0 = Math.floor(gz);
  const i1 = Math.min(i0 + 1, g.nx - 1);
  const k1 = Math.min(k0 + 1, g.nz - 1);
  const fx = gx - i0;
  const fz = gz - k0;
  const H = g.heights;
  const a = H[k0 * g.nx + i0]! + (H[k0 * g.nx + i1]! - H[k0 * g.nx + i0]!) * fx;
  const b = H[k1 * g.nx + i0]! + (H[k1 * g.nx + i1]! - H[k1 * g.nx + i0]!) * fx;
  return a + (b - a) * fz;
}

/**
 * Unit normal of the drawn surface at column (i, k): central differences of
 * the column heights (one-sided at the ends). The sunlight on the ground skin
 * follows the surface the staircase approximates, as the slice's does
 * (src/sim/terrain.ts `groundNormal`).
 */
export function groundNormal(g: VolumeGround, i: number, k: number): [number, number, number] {
  if (g.flat) return [0, 1, 0];
  const H = (ii: number, kk: number) =>
    g.heights[Math.max(0, Math.min(g.nz - 1, kk)) * g.nx + Math.max(0, Math.min(g.nx - 1, ii))]!;
  const dx = (H(i + 1, k) - H(i - 1, k)) / ((Math.min(i + 1, g.nx - 1) - Math.max(i - 1, 0)) * g.h[0]);
  const dz = (H(i, k + 1) - H(i, k - 1)) / ((Math.min(k + 1, g.nz - 1) - Math.max(k - 1, 0)) * g.h[2]);
  if (dx === 0 && dz === 0) return [0, 1, 0];
  const len = Math.hypot(dx, 1, dz);
  return [-dx / len, 1 / len, -dz / len];
}

/** Rows the ground may fill: the top `EDGE_CLEAR + 1` stay air, as for colliders (voxelize.ts `voxelizable`). */
export const groundRowLimit = (g: GridDims): number => g.ny - EDGE_CLEAR - 1;

/**
 * Ground cells of column (i, k): the rows whose centre is at or below the
 * column height, in f32 exactly as voxelize.wgsl `voxelize_terrain` computes
 * `(f32(j) + 0.5) * h.y <= height`.
 */
export function groundCellRows(g: VolumeGround, i: number, k: number): number {
  const top = g.heights[k * g.nx + i]!;
  const hy = Math.fround(g.h[1]);
  const limit = groundRowLimit(g);
  let j = 0;
  while (j < limit && Math.fround((j + 0.5) * hy) <= top) j++;
  return j;
}

/** Merge the ground into `mask` (the CPU twin of `voxelize_terrain`; the ground wins over colliders). */
export function voxelizeGroundCpu(g: VolumeGround, mask: Uint32Array): Uint32Array {
  if (g.flat) return mask;
  for (let k = 0; k < g.nz; k++) {
    for (let i = 0; i < g.nx; i++) {
      const rows = groundCellRows(g, i, k);
      for (let j = 0; j < rows; j++) mask[(k * g.ny + j) * g.nx + i] = VOL_TERRAIN_MASK;
    }
  }
  return mask;
}

/** True when mask value `m` is ground. */
export const isGroundMask = (m: number): boolean => m === VOL_TERRAIN_MASK;

/**
 * World height (m) of an emitter whose `y` is its height above the drawn
 * ground, at least 5 cm above the ground cells of its column (the staircase
 * can stand up to half a cell above the surface) and a metre below the open
 * top. Flat ground: `y` itself.
 */
export function emitterWorldY(g: VolumeGround, em: { x: number; y: number; z: number }): number {
  if (g.flat) return em.y;
  const i = Math.max(0, Math.min(g.nx - 1, Math.floor(em.x / g.h[0])));
  const k = Math.max(0, Math.min(g.nz - 1, Math.floor(em.z / g.h[2])));
  const cells = groundCellRows(g, i, k) * g.h[1];
  return Math.min(VOLUME_DOMAIN.h - 1, Math.max(groundAt(g, em.x, em.z) + em.y, cells + 0.05));
}

// --- Placing the yard on the ground ------------------------------------------------

export interface Footprint { x0: number; x1: number; z0: number; z1: number }

function footprint(prims: readonly GltfPrimitive[]): Footprint | null {
  let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (const p of prims) {
    for (let v = 0; v < p.positions.length; v += 3) {
      x0 = Math.min(x0, p.positions[v]!);
      x1 = Math.max(x1, p.positions[v]!);
      z0 = Math.min(z0, p.positions[v + 2]!);
      z1 = Math.max(z1, p.positions[v + 2]!);
    }
  }
  return x0 <= x1 ? { x0, x1, z0, z1 } : null;
}

/**
 * Lowest and highest ground under a footprint. The surface is bilinear between
 * column centres, so its extremes over a rectangle are at crossings of the
 * rectangle's edges and the column-centre lines inside it: every crossing is
 * evaluated.
 */
export function groundRange(g: VolumeGround, f: Footprint): [number, number] {
  if (g.flat) return [0, 0];
  const lines = (lo: number, hi: number, h: number, n: number) => {
    const out = [lo, hi];
    for (let c = Math.max(0, Math.ceil(lo / h - 0.5)); c < n && (c + 0.5) * h < hi; c++) out.push((c + 0.5) * h);
    return out;
  };
  let [lo, hi] = [Infinity, -Infinity];
  for (const x of lines(f.x0, f.x1, g.h[0], g.nx)) {
    for (const z of lines(f.z0, f.z1, g.h[2], g.nz)) {
      const y = groundAt(g, x, z);
      lo = Math.min(lo, y);
      hi = Math.max(hi, y);
    }
  }
  return [lo, hi];
}

export const minGroundUnder = (g: VolumeGround, f: Footprint): number => groundRange(g, f)[0];

/** A base height for a rigid object: the lowest ground under it, down to a whole default-grid row. */
export const snapBase = (y: number): number => Math.max(0, Math.floor(y / PLACE_SNAP + 1e-6) * PLACE_SNAP);

function lifted(prims: readonly GltfPrimitive[], dy: number): GltfPrimitive[] {
  if (dy === 0) return [...prims];
  return prims.map((p) => {
    const positions = Float32Array.from(p.positions);
    for (let v = 1; v < positions.length; v += 3) positions[v] = positions[v]! + dy;
    return { ...p, positions };
  });
}

interface Vtx { p: [number, number, number]; n: [number, number, number] }

/**
 * The outline of a triangle with a vertex added wherever it crosses one of the
 * planes `cuts` (ascending x). A crossing is worked out from the edge's end with
 * the smaller x, so two triangles sharing an edge get the same vertices on it
 * and a closed mesh stays closed.
 */
function cutOutline(tri: readonly Vtx[], cuts: readonly number[]): Vtx[] {
  const out: Vtx[] = [];
  tri.forEach((u, a) => {
    const v = tri[(a + 1) % tri.length]!;
    out.push(u);
    const forward = u.p[0] < v.p[0];
    const [lo, hi] = forward ? [u, v] : [v, u];
    const on = cuts.filter((c) => c > lo.p[0] && c < hi.p[0]).map((c): Vtx => {
      const t = (c - lo.p[0]) / (hi.p[0] - lo.p[0]);
      const lerp = (x: number, y: number) => x + (y - x) * t;
      const n: Vtx['n'] = [lerp(lo.n[0], hi.n[0]), lerp(lo.n[1], hi.n[1]), lerp(lo.n[2], hi.n[2])];
      const l = Math.hypot(...n) || 1;
      return { p: [c, lerp(lo.p[1], hi.p[1]), lerp(lo.p[2], hi.p[2])], n: [n[0] / l, n[1] / l, n[2] / l] };
    });
    out.push(...(forward ? on : on.reverse()));
  });
  return out;
}

/**
 * An object that follows the ground (a fence, a wall): every triangle is cut at
 * the column-centre planes x = (i + 0.5) hx, where the drawn surface bends, and
 * each vertex is raised by the ground under it, so the object's foot runs
 * along the drawn ground exactly.
 */
function draped(prims: readonly GltfPrimitive[], g: VolumeGround): GltfPrimitive[] {
  const cuts = Array.from({ length: g.nx }, (_, i) => (i + 0.5) * g.h[0]);
  return prims.map((p) => {
    const pos: number[] = [];
    const nrm: number[] = [];
    const vtx = (i: number): Vtx => ({
      p: [p.positions[i * 3]!, p.positions[i * 3 + 1]!, p.positions[i * 3 + 2]!],
      n: [p.normals[i * 3]!, p.normals[i * 3 + 1]!, p.normals[i * 3 + 2]!],
    });
    for (let t = 0; t < p.indices.length; t += 3) {
      const tri = [vtx(p.indices[t]!), vtx(p.indices[t + 1]!), vtx(p.indices[t + 2]!)];
      const lo = Math.min(...tri.map((v) => v.p[0]));
      const hi = Math.max(...tri.map((v) => v.p[0]));
      const inner = cuts.filter((c) => c > lo && c < hi);
      const outline = cutOutline(tri, inner);
      const bounds = [-Infinity, ...inner, Infinity];
      for (let s = 0; s + 1 < bounds.length; s++) {
        // The triangle is convex: its part between two planes is the outline's vertices there.
        const poly = outline.filter((v) => v.p[0] >= bounds[s]! && v.p[0] <= bounds[s + 1]!);
        for (let f = 1; f + 1 < poly.length; f++) {
          for (const v of [poly[0]!, poly[f]!, poly[f + 1]!]) {
            pos.push(v.p[0], v.p[1] + groundAt(g, v.p[0], v.p[2]), v.p[2]);
            nrm.push(...v.n);
          }
        }
      }
    }
    const count = pos.length / 3;
    return {
      ...p,
      positions: Float32Array.from(pos),
      normals: Float32Array.from(nrm),
      indices: Uint32Array.from({ length: count }, (_, i) => i),
    };
  });
}

/**
 * The yard standing on `g`. Rigid objects (houses, trunks and their
 * colliders) are raised to the lowest ground under them, down to a whole row
 * of the default grid, so the uphill side of a house is dug into the slope;
 * a tree's trunk, collider and crown move together, and so do all the parts of
 * one scene object (`owner`). Objects marked `"ground": "follow"` in the asset
 * (the back fence) are draped over the ground. Flat ground returns `yard`
 * itself.
 */
export function placeYard(yard: YardScene, g: VolumeGround): YardScene {
  if (g.flat) return yard;
  const prints = yard.objects.map((o) => footprint(o.primitives));
  // Parts of a scene object: the lowest ground under any of them.
  const ownerLift = new Map<number, number>();
  yard.objects.forEach((o, oi) => {
    const f = prints[oi];
    if (o.owner === undefined || !f || o.ground === 'follow') return;
    ownerLift.set(o.owner, Math.min(ownerLift.get(o.owner) ?? Infinity, minGroundUnder(g, f)));
  });
  // A tree's parts: what sways with it, and small solid objects under its crown (its trunk collider).
  const treeLift = yard.trees.map((t, ti) => {
    let m = t.owner === undefined ? Infinity : ownerLift.get(t.owner) ?? Infinity;
    if (t.owner === undefined) yard.objects.forEach((o, oi) => {
      const f = prints[oi];
      if (!f || o.ground === 'follow') return;
      const under = !o.sway && f.x0 <= t.crown[0] && t.crown[0] <= f.x1 && f.z0 <= t.crown[2] && t.crown[2] <= f.z1
        && Math.max(f.x1 - f.x0, f.z1 - f.z0) < 2 * t.crownRadius;
      if (o.sway?.tree === ti || under) m = Math.min(m, minGroundUnder(g, f));
    });
    if (m === Infinity) {
      const r = t.trunkRadius;
      m = minGroundUnder(g, { x0: t.crown[0] - r, x1: t.crown[0] + r, z0: t.crown[2] - r, z1: t.crown[2] + r });
    }
    return snapBase(m);
  });
  const objectTree = yard.objects.map((o, oi) => {
    if (o.owner !== undefined) return -1;
    if (o.sway) return o.sway.tree;
    const f = prints[oi];
    if (!f || o.ground === 'follow') return -1;
    return yard.trees.findIndex((t) => f.x0 <= t.crown[0] && t.crown[0] <= f.x1 && f.z0 <= t.crown[2] && t.crown[2] <= f.z1
      && Math.max(f.x1 - f.x0, f.z1 - f.z0) < 2 * t.crownRadius);
  });

  const objects: YardObject[] = yard.objects.map((o, oi) => {
    if (o.ground === 'follow') return { ...o, primitives: draped(o.primitives, g) };
    const f = prints[oi];
    const ti = objectTree[oi]!;
    const dy = ti >= 0 ? treeLift[ti]!
      : o.owner !== undefined ? snapBase(ownerLift.get(o.owner) ?? 0)
        : f ? snapBase(minGroundUnder(g, f)) : 0;
    return {
      ...o,
      primitives: lifted(o.primitives, dy),
      sway: o.sway ? { ...o.sway, from: o.sway.from + dy, to: o.sway.to + dy } : null,
    };
  });
  const trees: YardTree[] = yard.trees.map((t, ti) => ({
    ...t,
    crown: [t.crown[0], t.crown[1] + treeLift[ti]!, t.crown[2]],
    base: t.base + treeLift[ti]!,
  }));
  const colliders: ColliderObject[] = objects
    .filter((o) => o.solid)
    .map((o) => ({ name: o.name, mode: o.solid!, triangles: primitiveTriangles(o.primitives), owner: o.owner }));
  return { objects, trees, colliders, warnings: yard.warnings };
}
