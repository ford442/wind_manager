import { LAYOUT } from '../render/sceneData';
import {
  absorbedSunlight,
  cellCountOf,
  floorSlotsOf,
  skinInit,
  type CellData,
  type CellGrid,
  type Sun,
} from '../physics/cellData';
import { cellSize, type Params } from './params';
import type { SolidLayout } from './solids';
import { TERRAIN_MASK, groundNormal, terrainSurface } from './terrain';

/**
 * The slice's static cell data (src/physics/cellData.ts): tree crowns as leaf
 * area density, sunlight on the ground, and the ground row of every column.
 */

export const sliceGrid = (p: Params): CellGrid => ({ n: [p.nx, p.ny], h: [cellSize(p), cellSize(p)] });

/**
 * A tree's crown: an ellipse above the solid trunk, from half the tree's
 * height (where the trunk solid ends) to just past its top. Metres.
 */
export interface Crown {
  cx: number;
  cy: number;
  rx: number;
  ry: number;
}

export function sliceCrowns(solids: SolidLayout): Crown[] {
  return solids.boxes
    .filter((b) => b.kind === 'trunk')
    .map((b) => {
      const td = LAYOUT.trees[b.layoutIndex]!;
      const H = td.height * td.depth;
      return { cx: b.cx, cy: b.base + 0.7 * H, rx: 0.3 * H, ry: 0.34 * H };
    });
}

/** Leaf area density per cell: `lad` m²/m³ inside every crown, in fluid cells only. */
export function sliceLad(p: Params, solids: SolidLayout, lad: number): Float32Array<ArrayBuffer> {
  const { nx, ny } = p;
  const h = cellSize(p);
  const out = new Float32Array(nx * ny);
  if (lad <= 0) return out;
  for (const c of sliceCrowns(solids)) {
    const i0 = Math.max(0, Math.floor((c.cx - c.rx) / h));
    const i1 = Math.min(nx - 1, Math.ceil((c.cx + c.rx) / h));
    const j0 = Math.max(0, Math.floor((c.cy - c.ry) / h));
    const j1 = Math.min(ny - 1, Math.ceil((c.cy + c.ry) / h));
    for (let j = j0; j <= j1; j++) {
      for (let i = i0; i <= i1; i++) {
        const dx = ((i + 0.5) * h - c.cx) / c.rx;
        const dy = ((j + 0.5) * h - c.cy) / c.ry;
        const k = j * nx + i;
        if (dx * dx + dy * dy <= 1 && solids.mask[k] === 0) out[k] = lad;
      }
    }
  }
  return out;
}

/** The slice's sun: `sunAngleDeg` from the zenith in the x-y plane. */
export function sliceSun(p: Params): Sun {
  const a = (p.sunAngleDeg * Math.PI) / 180;
  return { dir: [Math.sin(a), Math.cos(a)], flux: p.sunFlux };
}

export function sliceCellData(p: Params, solids: SolidLayout): CellData {
  const g = sliceGrid(p);
  const lad = sliceLad(p, solids, p.canopyLad);
  const groundRow = new Uint32Array(floorSlotsOf(g));
  groundRow.set(solids.terrain);
  // Only `surface_energy` reads the sunlight: without it, skip the march.
  if (!p.surfaceEnergy) return { lad, sw: new Float32Array(groundRow.length), groundRow };
  const surface = terrainSurface(p);
  const sw = absorbedSunlight(
    g, solids.mask, lad, groundRow, sliceSun(p), (f) => groundNormal(p, f),
    { value: TERRAIN_MASK, height: (pos) => surface(pos[0]!) },
  );
  return { lad, sw, groundRow };
}

/** Everything the cell data depends on besides the mask (a change rewrites it). */
export const cellDataKey = (p: Params): string =>
  [p.canopyLad, p.surfaceEnergy ? `${p.sunAngleDeg}|${p.sunFlux}` : 'no sun'].join('|');

/** Skin temperatures in equilibrium with the current sun. */
export const sliceSkinInit = (p: Params, data: CellData): Float32Array<ArrayBuffer> => skinInit(data.sw, p.tAmb);

export { cellCountOf, floorSlotsOf };
