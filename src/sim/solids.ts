import { LAYOUT, SOLID_GEOMETRY } from '../render/sceneData';
import { defaultSliceScene } from '../scene/defaults';
import { thinNote, type ThinObject } from '../scene/notes';
import { MAX_OBJECTS, objectName, type BoxKind, type BoxObject, type Scene } from '../scene/objects';
import { cellSize, type Params } from './params';
import { TERRAIN_ID, TERRAIN_MASK, terrainRows } from './terrain';

/**
 * The slice's scene (src/scene/objects.ts) rasterized into solid cells.
 *
 * One `u32` per cell: `0` is fluid, `id + 1` is inside object `id`, its index
 * in the scene (the built-in layout: houses, then trees). A house is its body
 * and a stepped roof, a tree its trunk; walls, fences and blocks are boxes.
 * The same {@link SolidBox} list is uploaded to the environment pass, so a
 * drawn house sits exactly on the cells that block the wind. Terrain
 * (src/sim/terrain.ts) is rasterized first, as `TERRAIN_MASK`; objects stand on
 * it (their bodies reach down to the lowest ground under them).
 *
 * Mirrors: `MAX_SOLIDS` / `N_SOLID_FACES` in `common.wgsl`; `SolidDef` in
 * `environment.wgsl` (packed by {@link packSolidDefs}).
 */

/** Solid ids the shaders and buffers have room for; how many are used is `Params.solid_count`. */
export const MAX_SOLIDS = MAX_OBJECTS;
if (TERRAIN_ID !== MAX_SOLIDS) throw new Error('terrain.ts TERRAIN_ID must follow the last solid id');
/** Wettable faces per solid: [left wall, right wall]. */
export const N_SOLID_FACES = 2;
/** Floats per solid in the environment scene buffer (five vec4f). */
export const SOLID_DEF_FLOATS = 20;

/** Cells kept open at the sides, so `boundaries` (buoyancy.wgsl) never reads a cell it rewrites. */
export const SLICE_EDGE_CELLS = 2;
/** Rows kept open at the top. */
export const SLICE_TOP_CELLS = 3;

export interface SolidBox {
  kind: BoxKind;
  /** Solid id: index into the scene, the mask value (`id + 1`) and the face-wetness slots. */
  id: number;
  object: BoxObject;
  /** False: outside the domain's clear part, so neither solid nor drawn. */
  inside: boolean;
  /** Reaches into the open rows at the top (on high ground), so its top is not solid. */
  cut: boolean;
  /** Snapped body extent in cells: columns `[i0, i1)`, rows `[j0, j1)` (j0: the ground under it). */
  i0: number;
  i1: number;
  j0: number;
  j1: number;
  /** The same extent in metres (`base` = j0 · h, `top` = j1 · h). */
  x0: number;
  x1: number;
  base: number;
  top: number;
  /** Roof triangle above `top` (houses; zero for the rest): apex at `cx`. */
  cx: number;
  roofHalf: number;
  roofH: number;
}

export interface SolidLayout {
  nx: number;
  ny: number;
  h: number;
  enabled: boolean;
  boxes: SolidBox[];
  /** Per-cell mask, `nx * ny`, row-major from the floor (`j * nx + i`). */
  mask: Uint32Array<ArrayBuffer>;
  /** Number of object cells (0 when obstacles are off; terrain not counted). */
  solidCells: number;
  /** Terrain rows per column (all 0 on flat ground). */
  terrain: Int32Array;
}

/** The objects `p` simulates: its scene, or the built-in layout for its domain. */
export function sceneObjects(p: Params): readonly BoxObject[] {
  // The slice's parser and editor never put a model in the scene.
  return (p.scene as readonly BoxObject[] | null) ?? defaultSliceScene(p.domainW, p.domainH);
}

/** Solid ids in use (`Params.solid_count`). */
export const solidCount = (p: Params): number =>
  Math.min(MAX_SOLIDS, p.scene?.length ?? LAYOUT.houses.length + LAYOUT.trees.length);

/** Snapped cell boxes for every object (independent of `solidObstacles`). */
export function solidBoxes(p: Params, terrain: Int32Array = terrainRows(p)): SolidBox[] {
  const h = cellSize(p);
  const { nx, ny } = p;
  // Lowest / highest ground under columns [i0, i1).
  const groundRange = (i0: number, i1: number): [number, number] => {
    let lo = Infinity;
    let hi = 0;
    for (let i = i0; i < i1; i++) {
      lo = Math.min(lo, terrain[i] ?? 0);
      hi = Math.max(hi, terrain[i] ?? 0);
    }
    return [Number.isFinite(lo) ? lo : 0, hi];
  };
  const minI = SLICE_EDGE_CELLS;
  const maxI = nx - SLICE_EDGE_CELLS;
  const snapI = (x: number) => Math.max(minI, Math.min(maxI, Math.round(x / h)));
  const maxJ = ny - SLICE_TOP_CELLS;

  return sceneObjects(p).slice(0, MAX_SOLIDS).map((object, id): SolidBox => {
    const cx = object.x;
    let i0: number;
    let i1: number;
    if (object.kind === 'tree') {
      const cells = Math.max(1, Math.round(object.w / h));
      i0 = Math.max(minI, Math.min(maxI - cells, Math.round(cx / h - cells / 2)));
      i1 = i0 + cells;
    } else {
      i0 = Math.min(maxI - 1, snapI(cx - object.w / 2));
      i1 = Math.max(i0 + 1, snapI(cx + object.w / 2));
    }
    const [lo, floorJ] = groundRange(i0, i1);
    // Rows a body of `m` metres takes, at least one.
    const rows = (m: number) => Math.max(1, Math.round(m / h));
    let j0 = lo;
    // The row it would end at, and the one it does.
    let end: number;
    let j1: number;
    if (object.y > 0) {
      j0 = Math.min(maxJ - 1, floorJ + Math.round(object.y / h));
      end = floorJ + Math.round((object.y + object.h) / h);
      j1 = Math.max(j0 + 1, Math.min(maxJ, end));
    } else {
      const solidH = object.kind === 'tree' ? object.h * SOLID_GEOMETRY.trunkSolidFrac : object.h;
      end = floorJ + rows(solidH);
      j1 = Math.max(j0 + 1, Math.min(maxJ, end));
    }
    const x0 = i0 * h;
    const x1 = i1 * h;
    const top = j1 * h;
    const house = object.kind === 'house';
    const roofH = house ? (top - floorJ * h) * SOLID_GEOMETRY.roofHeightFrac : 0;
    return {
      kind: object.kind, id, object,
      inside: cx + object.w / 2 > minI * h && cx - object.w / 2 < maxI * h,
      cut: end > maxJ || top + roofH > (maxJ + 1) * h,
      i0, i1, j0, j1, x0, x1, base: j0 * h, top,
      cx: (x0 + x1) / 2,
      roofHalf: house ? (x1 - x0) / 2 + SOLID_GEOMETRY.roofOverhang : 0,
      roofH,
    };
  });
}

/** True if the cell centre `(xc, yc)` lies under `b`'s roof line. */
function inRoof(b: SolidBox, xc: number, yc: number): boolean {
  if (b.roofH <= 0 || yc < b.top) return false;
  const t = 1 - Math.abs(xc - b.cx) / b.roofHalf;
  return t > 0 && yc - b.top < b.roofH * t;
}

/**
 * Rasterize the solid mask for `p`'s scene, grid and domain. With
 * `p.solidObstacles` off the boxes are still returned (the scene draws them)
 * but the mask is empty.
 */
export function rasterizeSolids(p: Params): SolidLayout {
  const { nx, ny } = p;
  const h = cellSize(p);
  const terrain = terrainRows(p);
  const boxes = solidBoxes(p, terrain);
  const mask = new Uint32Array(nx * ny);
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < terrain[i]!; j++) mask[j * nx + i] = TERRAIN_MASK;
  }
  let solidCells = 0;
  if (p.solidObstacles) {
    for (const b of boxes) {
      if (!b.inside) continue;
      const roofTopJ = Math.min(ny - 2, Math.ceil((b.top + b.roofH) / h));
      const roofI0 = Math.max(SLICE_EDGE_CELLS, Math.floor((b.cx - b.roofHalf) / h));
      const roofI1 = Math.min(nx - SLICE_EDGE_CELLS, Math.ceil((b.cx + b.roofHalf) / h));
      for (let j = b.j0; j < roofTopJ || j < b.j1; j++) {
        const yc = (j + 0.5) * h;
        const lo = j < b.j1 ? b.i0 : roofI0;
        const hi = j < b.j1 ? b.i1 : roofI1;
        for (let i = lo; i < hi; i++) {
          if (j >= b.j1 && !inRoof(b, (i + 0.5) * h, yc)) continue;
          const k = j * nx + i;
          if (mask[k] === TERRAIN_MASK) continue; // the ground under it
          if (mask[k] === 0) solidCells++;
          mask[k] = b.id + 1;
        }
      }
    }
  }
  return { nx, ny, h, enabled: p.solidObstacles, boxes, mask, solidCells, terrain };
}

/** `SolidDef.a.w` in environment.wgsl. */
const KIND_CODE: Readonly<Record<BoxKind, number>> = { house: 0, tree: 1, wall: 2, fence: 3, block: 4 };
/** An object that is not drawn (outside the domain). */
const KIND_HIDDEN = 9;

/** Leaf layers of a drawn tree, by its height before the distance scale. */
const treeLayers = (height: number): number => (height > 4.2 + 1e-6 ? 5 : height > 3.2 + 1e-6 ? 4 : 3);

/**
 * Pack boxes for `environment.wgsl` `SolidDef` (metres, seconds):
 * `a = (x0, x1, top, kind)`, `b = (cx, roofHalf, roofH, chimney)`,
 * `c = (base, tree height, depth, phase)`,
 * `d = (sway sample height, trunkTau, foliageTau, windAmp)`,
 * `e = (sway sample x, leaf layers, 0, 0)`.
 */
export function packSolidDefs(boxes: readonly SolidBox[]): Float32Array<ArrayBuffer> {
  if (boxes.length > MAX_SOLIDS) throw new Error(`${boxes.length} solids > ${MAX_SOLIDS}`);
  const out = new Float32Array(MAX_SOLIDS * SOLID_DEF_FLOATS);
  boxes.forEach((b, s) => {
    const o = s * SOLID_DEF_FLOATS;
    const chimney = b.kind === 'house' && LAYOUT.houses[b.object.style]?.chimney;
    out.set([
      b.x0, b.x1, b.top, b.inside ? KIND_CODE[b.kind] : KIND_HIDDEN,
      b.cx, b.roofHalf, b.roofH, chimney ? 1 : 0,
      b.base,
    ], o);
    if (b.kind !== 'tree') return;
    const td = treeLook(b.object);
    const height = b.object.h / td.depth;
    out.set([
      b.object.h, td.depth, td.phase,
      height * td.sampleYFrac, td.trunkTau, td.foliageTau, td.windAmp,
      b.object.x, treeLayers(height),
    ], o + 9);
  });
  return out;
}

/** The built-in tree whose shape and sway `o` has. */
export function treeLook(o: BoxObject): (typeof LAYOUT.trees)[number] {
  return LAYOUT.trees[o.style] ?? LAYOUT.trees[0];
}

/** Trees back to front: far ones first, in scene order within a distance. */
export function treeDrawOrder(boxes: readonly SolidBox[]): number[] {
  return boxes
    .filter((b) => b.kind === 'tree')
    .map((b) => ({ depth: treeLook(b.object).depth, id: b.id }))
    .sort((a, b) => a.depth - b.depth)
    .map((t) => t.id);
}

/** What the grid makes of the scene that is not what is drawn. */
export function sliceSceneNotes(p: Params, scene: Scene = sceneObjects(p)): string[] {
  const h = cellSize(p);
  const notes: string[] = [];
  const thin: ThinObject[] = [];
  for (const b of solidBoxes(p)) {
    const name = objectName(scene, b.id);
    if (!b.inside) {
      notes.push(`${name} is outside the domain: it does not block the wind.`);
      continue;
    }
    if (b.cut) notes.push(`${name} reaches the top of the domain: what is above ${(p.domainH - SLICE_TOP_CELLS * h).toFixed(1)} m does not block the wind.`);
    const size = Math.min(b.object.w, b.kind === 'tree' ? Infinity : b.object.h);
    if (size < h * (1 - 1e-6)) thin.push({ name, size });
  }
  const note = thinNote(thin, h);
  return note ? [note, ...notes] : notes;
}
