import {
  absorbedSunlight,
  skinInit,
  type CellData,
  type CellGrid,
  type Sun,
} from '../physics/cellData';
import type { VolumeGrid } from './grid';
import { spacing } from './grid';
import type { VolumeParams } from './params';
import { sunSky } from './yardUniform';

/**
 * The yard volume's static cell data (src/physics/cellData.ts): the glTF
 * trees' crowns as leaf area density and sunlight on the lawn from the yard's
 * sun (the one the renderer lights the scene with). No terrain in the volume:
 * every ground row is 0.
 */

/** A crown: centre and radius (m), from the yard asset's trees. */
export interface VolCrown {
  readonly centre: readonly [number, number, number];
  readonly radius: number;
}

export const volumeCellGrid = (g: VolumeGrid): CellGrid => ({ n: [g.nx, g.ny, g.nz], h: spacing(g) });

/** `lad` m²/m³ in the fluid cells inside every crown sphere. */
export function volumeLad(g: VolumeGrid, mask: Uint32Array, crowns: readonly VolCrown[], lad: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(g.nx * g.ny * g.nz);
  if (lad <= 0) return out;
  const h = spacing(g);
  const dims = [g.nx, g.ny, g.nz] as const;
  for (const c of crowns) {
    const lo = c.centre.map((x, a) => Math.max(0, Math.floor((x - c.radius) / h[a]!)));
    const hi = c.centre.map((x, a) => Math.min(dims[a]! - 1, Math.ceil((x + c.radius) / h[a]!)));
    for (let k = lo[2]!; k <= hi[2]!; k++) {
      for (let j = lo[1]!; j <= hi[1]!; j++) {
        for (let i = lo[0]!; i <= hi[0]!; i++) {
          const d = Math.hypot(
            (i + 0.5) * h[0] - c.centre[0], (j + 0.5) * h[1] - c.centre[1], (k + 0.5) * h[2] - c.centre[2],
          );
          const idx = (k * g.ny + j) * g.nx + i;
          if (d <= c.radius && mask[idx] === 0) out[idx] = lad;
        }
      }
    }
  }
  return out;
}

export function volumeSun(p: VolumeParams): Sun {
  return { dir: sunSky(p.sunElevationDeg, p.sunAzimuthDeg).dir, flux: p.sunFlux };
}

export function volumeCellData(p: VolumeParams, g: VolumeGrid, mask: Uint32Array, crowns: readonly VolCrown[]): CellData {
  const grid = volumeCellGrid(g);
  const lad = volumeLad(g, mask, crowns, p.canopyLad);
  const groundRow = new Uint32Array(g.nx * g.nz);
  // Only `surface_energy` reads the sunlight: without it, skip the march (the
  // renderer's sun sliders then cost nothing here).
  const sw = p.surfaceEnergy
    ? absorbedSunlight(grid, mask, lad, groundRow, volumeSun(p))
    : new Float32Array(groundRow.length);
  return { lad, sw, groundRow };
}

/** Everything the cell data depends on besides the mask and the crowns. */
export const volumeCellDataKey = (p: VolumeParams): string =>
  [p.canopyLad, p.surfaceEnergy ? [p.sunElevationDeg, p.sunAzimuthDeg, p.sunFlux].join('|') : 'no sun'].join('|');

export const volumeSkinInit = (p: VolumeParams, data: CellData): Float32Array<ArrayBuffer> => skinInit(data.sw, p.tAmb);
