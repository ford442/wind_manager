import type { Params } from './params';

/**
 * Slice terrain: a heightfield ground, voxelized into the solid mask as cells
 * with the value {@link TERRAIN_MASK} (TERRAIN_ID + 1 in common.wgsl). The
 * solver needs nothing else: terrain cells are walls like any solid, so cold
 * air on a slope is a dense layer resting on an inclined wall and its weight
 * drives it downhill (katabatic flow). Drops landing on terrain land on the
 * ground (droplets.wgsl `vaporize_on_wall`), and the ground row of every column
 * (src/physics/cellData.ts) moves the surface physics onto the terrain.
 *
 * The profile is flat across the {@link TERRAIN_EDGE_COLS} outermost columns
 * on each side, so the open-side boundary condition (buoyancy.wgsl
 * `boundaries`, which copies the next column in) sees level ground.
 */
export type TerrainKind = 'flat' | 'slope' | 'hill' | 'valley';

export const TERRAIN_KINDS: readonly TerrainKind[] = ['flat', 'slope', 'hill', 'valley'];

export const TERRAIN_LABEL: Readonly<Record<TerrainKind, string>> = {
  flat: 'Flat lawn',
  slope: 'Slope (rising to the right)',
  hill: 'Hill (centre)',
  valley: 'Valley (centre)',
};

export function isTerrainKind(v: unknown): v is TerrainKind {
  return v === 'flat' || v === 'slope' || v === 'hill' || v === 'valley';
}

/** `TERRAIN_ID` in common.wgsl: one past the last id an object of the scene can have (`MAX_SOLIDS`). */
export const TERRAIN_ID = 64;
/** Mask value of a terrain cell. */
export const TERRAIN_MASK = TERRAIN_ID + 1;
/** Columns on each side held level. */
export const TERRAIN_EDGE_COLS = 4;
/** Largest rise (m), and the most rows terrain may fill (keep the top clear). */
export const TERRAIN_RISE_MAX = 3;

const smooth = (t: number): number => {
  const u = Math.max(0, Math.min(1, t));
  return u * u * (3 - 2 * u);
};

/**
 * Ground height (m) at x for a profile of total rise `rise` over a domain `w`
 * wide. Slope: a linear rise over the middle 80 % (level ends); hill / valley:
 * a smooth bump / trough over the middle 70 %.
 */
export function terrainHeight(kind: TerrainKind, rise: number, w: number, x: number): number {
  const t = x / w;
  switch (kind) {
    case 'slope':
      return rise * Math.max(0, Math.min(1, (t - 0.1) / 0.8));
    case 'hill': {
      const d = Math.abs(t - 0.5) / 0.35;
      return rise * (1 - smooth(d));
    }
    case 'valley': {
      const d = Math.abs(t - 0.5) / 0.35;
      return rise * smooth(d);
    }
    case 'flat':
      return 0;
  }
}

/**
 * Terrain rows per column (the first air row of the column on bare ground):
 * the profile sampled at column centres, snapped to whole cells, level across
 * the edge columns and capped well below the open top.
 */
export function terrainRows(p: Params): Int32Array {
  const { nx, ny } = p;
  const h = p.domainW / nx;
  const rows = new Int32Array(nx);
  if (p.terrain === 'flat' || p.terrainRise <= 0) return rows;
  const maxRows = Math.max(0, Math.floor(ny / 2) - 2);
  for (let i = 0; i < nx; i++) {
    const ic = Math.max(TERRAIN_EDGE_COLS, Math.min(nx - 1 - TERRAIN_EDGE_COLS, i));
    const z = terrainHeight(p.terrain, p.terrainRise, p.domainW, (ic + 0.5) * h);
    rows[i] = Math.max(0, Math.min(maxRows, Math.round(z / h)));
  }
  return rows;
}

/** A rasterized ground: `terrain[i]` rows in each of `nx` columns of width `h`. */
export interface RasterGround {
  readonly nx: number;
  readonly h: number;
  readonly terrain: Int32Array;
}

/** Ground height (m) under world x, as rasterized (whole cells). */
export function groundHeightAt(g: RasterGround, x: number): number {
  const i = Math.max(0, Math.min(g.nx - 1, Math.floor(x / g.h)));
  return g.terrain[i]! * g.h;
}

/**
 * The rasterized ground as `samples` heights (m) evenly spaced across the
 * domain, for the stylized scene (environment.wgsl `ground_h`).
 */
export function terrainProfile(g: RasterGround, samples: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(samples);
  const w = g.nx * g.h;
  for (let s = 0; s < samples; s++) out[s] = groundHeightAt(g, ((s + 0.5) / samples) * w);
  return out;
}

/**
 * The ground surface z(x) (m) the rasterized rows approximate: the profile
 * clamped to the level edge columns and below the open top, as `terrainRows`
 * samples it.
 */
export function terrainSurface(p: Params): (x: number) => number {
  const { nx, ny } = p;
  if (p.terrain === 'flat' || p.terrainRise <= 0) return () => 0;
  const h = p.domainW / nx;
  const zMax = Math.max(0, Math.floor(ny / 2) - 2) * h;
  const lo = (TERRAIN_EDGE_COLS + 0.5) * h;
  const hi = (nx - 1 - TERRAIN_EDGE_COLS + 0.5) * h;
  return (x) => Math.min(zMax, terrainHeight(p.terrain, p.terrainRise, p.domainW, Math.max(lo, Math.min(hi, x))));
}

/**
 * Unit ground normal [nx, ny] of column i, for the sunlight. It follows the
 * surface the staircase approximates (`terrainSurface`), not the staircase: a
 * gentle slope's cells step up only every few columns, and differencing those
 * steps would stripe the lit ground.
 */
export function groundNormal(p: Params, i: number): [number, number] {
  const { nx } = p;
  if (p.terrain === 'flat' || p.terrainRise <= 0) return [0, 1];
  if (i <= TERRAIN_EDGE_COLS || i >= nx - 1 - TERRAIN_EDGE_COLS) return [0, 1];
  const h = p.domainW / nx;
  const z = terrainSurface(p);
  const xc = (i + 0.5) * h;
  const slope = (z(xc + 0.5 * h) - z(xc - 0.5 * h)) / h;
  if (slope === 0) return [0, 1];
  const len = Math.hypot(slope, 1);
  return [-slope / len, 1 / len];
}
